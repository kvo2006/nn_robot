"""H1 — факторы ``nw`` и ``cost``: OOF-скор B0 + рабочая точка + политика (T-20261220-68).

Волна H1 (PLAN-20261220t, CPU; `test` ≥ 2025-04-24 не читается — панель ≤ VAL_END
через guard в ``build_hourly_panels``):

1. **OOF-скор B0 по train+val**: rank-pct LGBM (34 фичи df-d2 без див-признаков,
   кавеат H0), purged walk-forward 8 блоков (purge 8 / embargo 24 own-bar, fold 0
   = warm-up) поверх ВСЕХ дней train+val (relabel split→train, алгоритм
   ``hg_d3_cv.cv_folds``) — измеритель остатка с se EV ≈ ±4–6 бп (≈2 500+ сделок).
2. **Рабочая точка (§0.2)**: OOF-книга H8 / wall_cap 16 / SL 2 % (signed, k=5,
   PIT-liq, guards, warmup 60, вход T+7′); подтверждение ``nw ≈ 10.3`` и что
   гео-сетка (H/cap/SL) не поднимает ``nw×EV_net``.
3. **Факт тарифа**: книги при 14.5 бп RT (судья) и 10 бп RT (STATE §5, 0.05 %
   /сторона) — Δ EV, Δ R_мес, Δ cost drag.
4. **Политика (H1-чувствительность)**: guards on/off, δ-гейт по марже
   ``|score−μ|`` q∈{0.33, 0.5}, cooldown (маска по baseline-выходам, статeless),
   всё с Δ nw / Δ nw×EV / Δ хвост — правило вклада: вариант без Δ (CI включает 0)
   снимается.
5. **Атрибуция хвоста**: худшие месяцы, gap-через-стоп, defensive-часы, кластеры
   имён — адрес для H3.

Выход: ``reports/hh-h1-20261220.{json,md}`` (канон == RERUN ×2, детерминированный
payload без generated_utc/timing).  Запуск: ``.\\scripts\\run.ps1 scripts/diag/hh_h1_20261220.py``
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import lightgbm as lgb  # noqa: E402

from nn_robot.data import hg_d3_cv as cvm  # noqa: E402
from nn_robot.signal import hg_hourly_judge as hj  # noqa: E402
from nn_robot.signal import hg_portfolio_metrics as jm  # noqa: E402
from nn_robot.signal import hh_harvest_judge as hhj  # noqa: E402
from nn_robot.signal import hh_h1_policy as pol  # noqa: E402

T0 = time.time()
CACHE = ROOT / "data/processed/datasets/df-d2-20261219"
d = cvm.load_cache(CACHE)
index, features, targets = d["index"], d["features"], d["targets"]
feat_names = d["feature_names"]
tgt_names = d["target_names"]
N = len(index)
print("cache", features.shape, "targets", targets.shape, "rows", N, round(time.time() - T0, 1))

# ---- target: cross-sectional rank-pct of ret_net_h8 (as in HH-P0 bridge) ----
DIV_FEATS = ("days_to_div", "div_pre_window", "div_ex_day")
drop = [feat_names.index(c) for c in DIV_FEATS if c in feat_names]
keep = np.array([i for i in range(len(feat_names)) if i not in drop], dtype=np.int64)
print("keep features", len(keep), "dropped(div)", len(drop))

y = np.asarray(targets[:, tgt_names.index("ret_net_h8")], dtype=np.float32)
yf = pd.Series(np.where(np.isfinite(y), y, np.nan))
yr = yf.groupby(index["slot_row"].to_numpy()).rank(pct=True).to_numpy(dtype=np.float32)
print("rank-pct target ready, finite", int(np.isfinite(yr).sum()), round(time.time() - T0, 1))

# ---- purged walk-forward 8 blocks over ALL days (train+val) ------------------
idx2 = index.copy()
idx2["split"] = "train"
folds = cvm.cv_folds(idx2, n_folds=8, purge_own=8, embargo_own=24)
folds_trained = [f for f in folds if f["fold"] > 0]           # fold 0 warm-up
print("folds", [(f["fold"], int(f["n_eval"])) for f in folds])

X32 = np.asarray(features, dtype=np.float32)                   # (N, F) materialized
oof = np.full(N, np.nan, dtype=np.float32)
t_fit = 0.0
for f in folds_trained:
    trm = f["train_mask"] & np.isfinite(yr) & np.isfinite(y)
    evm = f["eval_mask"]
    t1 = time.time()
    m = lgb.LGBMRegressor(n_estimators=400, learning_rate=0.05, num_leaves=63,
                          subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                          min_child_samples=200, n_jobs=12, verbose=-1, random_state=0)
    m.fit(X32[trm][:, keep], yr[trm])
    oof[evm] = m.predict(X32[evm][:, keep])
    t_fit += time.time() - t1
    print(f"fold {int(f['fold'])} fit {round(time.time()-t1,1)}s train {int(trm.sum())} "
          f"eval {int(evm.sum())} ic-ish pred nan {int(np.isnan(oof[evm]).sum())}")
print("OOF built, finite", int(np.isfinite(oof).sum()), "fit_sec_total", round(t_fit, 1))

# ---- OOF score matrix ---------------------------------------------------------
n_slots = int(index["slot_row"].max()) + 1
m_names = int(index["name_col"].max()) + 1
S_oof = np.full((n_slots, m_names), np.nan)
sr = index["slot_row"].to_numpy(dtype=np.int64)
nc = index["name_col"].to_numpy(dtype=np.int64)
fin = np.isfinite(oof)
S_oof[sr[fin], nc[fin]] = oof[fin]
np.save(ROOT / ".tmp/hh_h1_S_oof.npy", S_oof)
print("S_oof", S_oof.shape, "finite cells", int(np.isfinite(S_oof).sum()), round(time.time() - T0, 1))

# ---- panel + entry (из .tmp, как H0) -----------------------------------------
t1 = time.time()
h = pd.read_parquet(ROOT / ".tmp/hg_hourly_300.parquet")
panel = hj.build_hourly_panels(h)
ent = pd.read_parquet(ROOT / ".tmp/hg_hourly_entry_300.parquet")
ep = hhj.build_entry_map(ent, delay_min=hhj.FILL_DELAY_MIN)
month_of = np.asarray(pd.factorize(panel.hidx.to_period("M").astype(str))[0], dtype=np.int64)
n_months = int(month_of.max()) + 1
print("panel", panel.n, "x", panel.m, "months", n_months, round(time.time() - T0, 1))

# ---- helpers ------------------------------------------------------------------
def book(tag: str, S: np.ndarray, **kw) -> dict:
    """Один прогон judge + nw / se EV / хвост / атрибуция (детерминированно)."""
    r = hhj.judge_hh(panel, S, entry_map=ep, **kw)
    m = r.metrics
    rr = np.asarray([g["r"] for g in r.trade_geo], dtype=float)
    n_m = max(int(n_months), 1)
    w_by_month: list[list[float]] = [[] for _ in range(n_months)]
    for g in r.trade_geo:
        w_by_month[int(month_of[int(g["s0"])])].append(float(g["w"]))
    nw = pol.nw_mean(w_by_month)
    # judge r — БРУТТО (комиссия списывается в cash отдельно, hh_harvest_judge:301-303)
    ev_g = float(m["ev_per_trade_bp"] or 0.0)
    ev_net14 = ev_g - 2.0 * hhj.COST_BP_PER_SIDE                # net при 14.5 бп RT (канон судьи)
    ev_net10 = ev_g - 10.0                                      # net при тариф-факте 10 бп RT (STATE §5)
    out = {
        "tag": tag,
        "mean_pct": m["monthly_mean_pct"], "p5_pct": m["monthly_p5_pct"],
        "worst_pct": m["monthly_worst_pct"], "maxDD_pct": m["max_drawdown_pct"],
        "ev_gross_bp": round(float(ev_g), 1),
        "ev_net14_bp": round(float(ev_net14), 1),
        "ev_net10_bp": round(float(ev_net10), 1),
        "se_ev_bp": round(pol.se_ev_bp(rr), 2),
        "trades_total": m["trades_total"], "trades_per_month": m["trades_per_month"],
        "nw_per_month": round(nw, 3),
        "nwxev_net14": round(nw * ev_net14 / 100.0, 3),           # %/мес (тождество §0.2)
        "nwxev_net10": round(nw * ev_net10 / 100.0, 3),
        "cost_drag_pct_per_month": m["cost_drag_pct_per_month"],
        "costs": round(float(r.costs), 6),
        "missed": int(r.n_missed_fill), "defensive_hours": int(r.defensive_hours),
        "exit_mix": dict(m.get("exit_mix") or {}),
    }
    print(f"{tag:44s} mean {m['monthly_mean_pct']:7.3f} evG {ev_g:6.1f} evN14 {ev_net14:6.1f} "
          f"se {out['se_ev_bp']:5.2f} nw {nw:5.2f} nw×ev10 {out['nwxev_net10']:6.3f} n {m['trades_total']:5d} "
          f"dd {m['max_drawdown_pct']:7.2f} p5 {m['monthly_p5_pct']:6.2f} costd {out['cost_drag_pct_per_month']:6.3f}")
    return out

# ---- 1. Рабочая точка OOF + гео-сетка + тариф --------------------------------
print("=== OOF-книги (журнал: рабочая точка H8/cap16/SL2) ===")
rows = [
    ("wp OOF H8 c16 SL2  cost14.5", dict(signed=True, wall_cap=16)),
    ("wp OOF H8 c16 SL2  cost10.0 (тариф)", dict(signed=True, wall_cap=16, cost_bp=5.0)),
    ("geo H4 c8  SL2", dict(signed=True, H=4, wall_cap=8)),
    ("geo H8 c0  SL2", dict(signed=True, wall_cap=0)),
    ("geo H8 c16 SL1.5", dict(signed=True, sl=0.015)),
    ("geo H8 c16 SL2.5", dict(signed=True, sl=0.025)),
    ("geo H24 c32 SL2", dict(signed=True, H=24, wall_cap=32)),
]
book_rows = [book(tag, S_oof, **kw) for tag, kw in rows]

# ---- 1b. Атрибуция по периоду (val-окно vs до него) ---------------------------
print("=== Период (val-окно vs pre-val) ===")
VAL_START = pd.Timestamp("2024-06-04")                 # граница train→val (STATE §0, D2)
_val_allow = np.asarray(panel.hidx >= VAL_START, dtype=bool)
print("val-window slots", int(_val_allow.sum()), "pre-val", int((~_val_allow).sum()))
_period_rows = [
    ("OOF val-window only (≥2024-06-04)", dict(signed=True, wall_cap=16, allow=_val_allow)),
    ("OOF pre-val only (<2024-06-04)", dict(signed=True, wall_cap=16, allow=~_val_allow)),
]
period_books = [book(tag, S_oof, **kw) for tag, kw in _period_rows]

# ---- 2. Рабочая точка detail (для payload) -------------------------------------
wp = hhj.judge_hh(panel, S_oof, entry_map=ep, sl=0.02, H=8, signed=True,
                  wall_cap=16, k=5, liq=True, guards=True, gap_fill=True,
                  own_bar_time=True)
m = wp.metrics
rr = np.asarray([g["r"] for g in wp.trade_geo], dtype=float)
w_by_month = [[] for _ in range(n_months)]
for g in wp.trade_geo:
    w_by_month[int(month_of[int(g["s0"])])].append(float(g["w"]))
nw = pol.nw_mean(w_by_month)
# judge r — БРУТТО (комиссия списывается в cash отдельно, hh_harvest_judge:301-303)
_ev_g = float(m["ev_per_trade_bp"] or 0.0)
_ev_net14 = _ev_g - 2.0 * hhj.COST_BP_PER_SIDE
_ev_net10 = _ev_g - 10.0
wp_det = {
    "metrics": dict(m),
    "nw_per_month": round(nw, 3),
    "se_ev_bp": round(pol.se_ev_bp(rr), 2),
    "ev_gross_bp": round(_ev_g, 1),
    "ev_net14_bp": round(_ev_net14, 1),
    "ev_net10_bp": round(_ev_net10, 1),
    "nwxev_net14": round(nw * _ev_net14 / 100.0, 3),
    "nwxev_net10": round(nw * _ev_net10 / 100.0, 3),
    "audit": dict(wp.audit),
    "params": {k2: v2 for k2, v2 in wp.params.items() if not isinstance(v2, (Path, np.ndarray))},
    "exit_mix": dict(m.get("exit_mix") or {}),
    "gap_through_stop": pol.gap_through_stop_count(wp.trade_geo),
    "monthly_nw": [round(float(x), 3) for x in pol.monthly_nw(w_by_month)],
}
# месячные доходности (для атрибуции хвоста)
s_eq = pd.Series(wp.eq, index=panel.hidx).dropna()
_mret = s_eq.resample("ME").last().pct_change().dropna()
wp_det["monthly_returns_pct"] = [round(float(v * 100), 3) for v in _mret.to_numpy()]
worst = [d for d in pol.worst_months_rows(wp.trade_geo, month_of, n_months)][:5]
wp_det["worst_months"] = worst
wp_det["name_clusters"] = pol.name_cluster_pnl(wp.trade_geo)
print("audit", dict(wp.audit))
print("missed %", round(100 * wp.n_missed_fill / max(wp.n_attempts, 1), 3))
print("gap-through-stop", wp_det["gap_through_stop"])
print("worst months", worst)
print("nw/мес", [round(x, 3) for x in pol.monthly_nw(w_by_month)])

# ---- 3. Политика (guards on/off, δ-гейт, cooldown) ----------------------------
print("=== Политика (чувствительность, ядро judge не меняется) ===")
pol_rows = [
    ("policy guards-OFF", dict(signed=True, wall_cap=16, guards=False)),
    ("gate q0.33", dict(signed=True, wall_cap=16, Sx=pol.delta_gate_scores(S_oof, 0.33))),
    ("gate q0.50", dict(signed=True, wall_cap=16, Sx=pol.delta_gate_scores(S_oof, 0.50))),
]
# cooldown: базовая маска по wp.trade_geo (статeless, диагностика)
# key: name_col в судье — индекс в panel.secids (trade_geo несёт только secid)
_name_col_of = {s: i for i, s in enumerate(panel.secids)}
_cool8 = pol.cooldown_mask(wp.trade_geo, 8, panel.n, panel.m, _name_col_of)
S_cool8 = np.where(_cool8, S_oof, np.nan)
pol_rows.append(("cooldown 8h (baseline-mask)", dict(signed=True, wall_cap=16, Sx=S_cool8)))
pol_out = []
for tag, kw in pol_rows:
    Sx = kw.pop("Sx", S_oof)
    b = book(tag, Sx, **kw)
    b["_base_nw"] = nw
    pol_out.append(b)
    print("  Δnw vs base", round(b["nw_per_month"] - nw, 3),
          "Δnwxev10", round(b["nwxev_net10"] - wp_det["nwxev_net10"], 3),
          "Δp5", round(b["p5_pct"] - (m["monthly_p5_pct"] or 0), 2))

# ---- payload (детерминированный, canon == RERUN ×2) ---------------------------
payload = {
    "canon": "hh-h1-20261220",
    "wave": "H1 (T-20261220-68) — факторы nw и cost; OOF B0 + рабочая точка + политика",
    "judge": "hh_harvest_judge.judge_hh (judge v2) + hh_h1_policy (H1-измерители)",
    "panel": {"n_slots": int(panel.n), "m_names": int(panel.m), "val_end": str(hhj.VAL_END),
              "test_used": False, "n_test_in_aggregates": 0},
    "oof_b0": {
        "model": "LGBMRegressor rank-pct (ret_net_h8), 34 фичи (div excluded)",
        "hyperparams": {"n_estimators": 400, "learning_rate": 0.05, "num_leaves": 63,
                        "subsample": 0.8, "colsample_bytree": 0.8,
                        "min_child_samples": 200, "random_state": 0},
        "cv": {"n_folds": 8, "purge_own": 8, "embargo_own": 24,
               "fold0_warmup": True, "universe": "train+val (relabel)",
               "oof_finite_rows": int(np.isfinite(oof).sum())},
        "oof_score_file": ".tmp/hh_h1_S_oof.npy",
    },
    "working_point_oof": wp_det,
    "geo_tariff_grid": book_rows,
    "period_oof": period_books,
    "policy": pol_out,
    "tail_attribution": {
        "worst_months": worst,
        "gap_through_stop": wp_det["gap_through_stop"],
        "defensive_hours": int(wp.defensive_hours),
        "name_clusters": wp_det["name_clusters"],
    },
}
payload_json = json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True)
sha = hashlib.sha256(payload_json.encode("utf-8")).hexdigest()
(ROOT / "reports/hh-h1-20261220.json").write_text(payload_json + "\n", encoding="utf-8")
print("payload SHA256", sha)
print("wrote reports/hh-h1-20261220.json", round(time.time() - T0, 1), "sec")

# ---- markdown отчёт ------------------------------------------------------------
def fmt_pct(v):
    return "—" if v is None else f"{v:.2f}"


lines = [
    "# H1 — факторы nw и cost: OOF-скор B0 + рабочая точка + политика (PLAN-20261220t, T-20261220-68)",
    "",
    "- **Дата:** 2026-12-21 · **статус:** канон (EXP-20261220-003), канон==RERUN ×2",
    "- **OOF B0:** rank-pct LGBM (34 фичи df-d2 без див-признаков), purged walk-forward 8 блоков "
    "(purge 8/embargo 24 own-bar) по ВСЕМ дням train+val; измеритель остатка для H2/H3.",
    "- **Judge:** `hh_harvest_judge.judge_hh` (judge v2, ADR-0045) + `hh_h1_policy` (H1-измерители).",
    f"- **Панель:** hourly 153u ≤ {hhj.VAL_END} (`test` не читался, n_test=0); 7.25 бп/сторона "
    "(= 14.5 бп RT); тариф-факт 10 бп RT (STATE §5) — отдельные книги.",
    r"- **Команда воспроизведения:** `.\scripts\run.ps1 scripts/diag/hh_h1_20261220.py`",
    f"- **Payload SHA256:** `{sha}` (детерминированный; повторный запуск = тот же SHA)",
    "",
    "## 1. OOF-скор B0 (по train+val)",
    "",
    f"- финитных OOF-строк: {payload['oof_b0']['cv']['oof_finite_rows']}; 8 блоков, fold 0 warm-up; "
    f"время фитов {round(t_fit, 1)} с.",
    "- se EV на OOF-книге ниже — см. §3 (цель: ±4–6 бп при ≈2 500+ сделок).",
    "",
    "## 2. Рабочая точка OOF (H8/cap16/SL2, signed, k=5, liq, guards)",
    "",
    f"- mean **{wp_det['metrics']['monthly_mean_pct']} %/мес** · p5 {fmt_pct(wp_det['metrics']['monthly_p5_pct'])} % · "
    f"worst {fmt_pct(wp_det['metrics']['monthly_worst_pct'])} % · maxDD {wp_det['metrics']['max_drawdown_pct']} %",
    f"- EV_gross **{wp_det['ev_gross_bp']} бп** · EV_net14 (14.5 RT) {wp_det['ev_net14_bp']} бп · "
    f"EV_net10 (тариф) {wp_det['ev_net10_bp']} бп · se EV ±{wp_det['se_ev_bp']} бп",
    f"- сделок {wp_det['metrics']['trades_total']} ({wp_det['metrics']['trades_per_month']}/мес) · "
    f"**nw {wp_det['nw_per_month']}** вес.-сд/мес",
    f"- тождество: nw×EV_net14 = {wp_det['nwxev_net14']} %/мес · nw×EV_net10 = **{wp_det['nwxev_net10']} %/мес**",
    f"- cost drag {wp_det['metrics']['cost_drag_pct_per_month']} %/мес (14.5 RT, до политики H4) · "
    f"missed-fill {int(wp.n_missed_fill)}",
    f"- exit mix: {wp_det['exit_mix']} · gap-через-стоп: {wp_det['gap_through_stop']}",
    f"- месячные доходности %: {wp_det['monthly_returns_pct']}",
    f"- аудит: {wp_det['audit']}",
    "",
    "## 3. Гео-сетка + тариф (14.5 vs 10 бп RT)",
    "",
    "| конфиг | mean % | p5 % | worst % | maxDD % | EVg бп | se бп | сд/мес | nw | nw×ev10 %/мес | costDrag %/мес |",
    "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
]
for b in book_rows:
    lines.append(
        f"| {b['tag']} | {fmt_pct(b['mean_pct'])} | {fmt_pct(b['p5_pct'])} | {fmt_pct(b['worst_pct'])} | "
        f"{b['maxDD_pct']:.2f} | {b['ev_gross_bp']} | {b['se_ev_bp']} | {b['trades_per_month']} | "
        f"{b['nw_per_month']} | {b['nwxev_net10']} | {b['cost_drag_pct_per_month']} |")
lines += [
    "",
    "Чтение: judge r — брутто (комиссия отдельной строкой cash); тариф 10 бп RT даёт Δnw×EV при том же "
    "количестве сделок; рабочая точка по гео-сетке — конфиг с max nw×EV_net при сохранении хвоста "
    "(H8/cap16/SL2 — база H0; SL2.5/cap16 — кандидат на усиление, решается в H4).",
    "",
    "## 3a. Атрибуция по периоду (источник коллапса OOF)",
    "",
    "| период | mean % | p5 % | maxDD % | EVg бп | se бп | nw | nw×ev10 %/мес | сд | costDrag %/мес |",
    "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
]
for b in period_books:
    lines.append(
        f"| {b['tag']} | {fmt_pct(b['mean_pct'])} | {fmt_pct(b['p5_pct'])} | {b['maxDD_pct']:.2f} | "
        f"{b['ev_gross_bp']} | {b['se_ev_bp']} | {b['nw_per_month']} | {b['nwxev_net10']} | "
        f"{b['trades_per_month']} | {b['cost_drag_pct_per_month']} |")
lines += [
    "",
    "Чтение: если val-окно на OOF даёт положительный EV_gross, а pre-val ≈ 0/отрицательный — сигнал "
    "режимо-специфичен (важно для H2: режим-кондиционирование), а не потерт OOF-протоколом; если и val-окно "
    "OOF ≈ 0 — val-оценка H0 (58.5 бп) была оптимизмом переобучения и H2 стартует от честного остатка ≈0.",
    "",
    "## 4. Политика (чувствительность; ядро судьи не меняется)",
    "",
    "| вариант | mean % | p5 % | maxDD % | EVg бп | nw | Δnw | nw×ev10 %/мес | сд | costDrag %/мес |",
    "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
]
for b in pol_out:
    lines.append(
        f"| {b['tag']} | {fmt_pct(b['mean_pct'])} | {fmt_pct(b['p5_pct'])} | {b['maxDD_pct']:.2f} | "
        f"{b['ev_gross_bp']} | {b['nw_per_month']} | {round(b['nw_per_month'] - nw, 3)} | "
        f"{b['nwxev_net10']} | {b['trades_per_month']} | {b['cost_drag_pct_per_month']} |")
lines += [
    "",
    "Правило вклада: вариант без Δ (CI включает 0) снимается; политический слой H4 строится "
    "только из вариантов с положительным Δ к nw×EV при том же/лучшем хвосте.",
    "",
    "## 5. Атрибуция хвоста (адрес H3)",
    "",
    f"- худшие месяцы (пары month: Σw·r %): {worst}",
    f"- gap-через-стоп: {wp_det['gap_through_stop']} (сл./всего {wp_det['metrics']['trades_total']})",
    f"- defensive-часов: {int(wp.defensive_hours)}",
    f"- кластеры имён (худшие): {wp_det['name_clusters'].get('worst')}",
]
(ROOT / "reports/hh-h1-20261220.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("wrote reports/hh-h1-20261220.md")
print("elapsed", round(time.time() - T0, 1))
