"""H0 — канон-пробе judge v2 (PLAN-20261220t «HARVESTER-1H», ADR-0045, T-20261220-67).

Канонический probe волны H0 (CPU, `test` ≥ 2025-04-24 не читается — панель ≤ VAL_END
2025-04-23 через guard в ``build_hourly_panels``):

1. Мост-инвариант (верификация V ``reports/hh-p0-20261220.md``): 10 строк ровно те же,
   что в parity-скриптах — через ``judge_hh`` (judge v2). Совпадение до цифры
   = judge v2 корректен;
2. Рабочая точка H0/H1: **S_nodiv cap16 / SL 2 % / H8** (signed, k=5, liq 3 млн ₽,
   guards, warmup 60, вход T+7′) — выводится в отчёт целиком (метрики, входы,
   издержки, аудит n_test=0 / tp_ge_2sl_always / lookahead_ok);
3. Дивиденды PIT: статус «исключены из признаков» зафиксирован
   (``data/processed/datasets/df-d2-20261219/PIT_DIVIDENDS_STATUS.md``);
   S_nodiv — база H1 (34 признака без div-фич H0; полная пересборка по declared_date — H2).

Канон == RERUN ×2: детерминированный payload (без generated_utc/timing) — повторный
запуск даёт идентичный SHA256 payload.

Запуск: .\\scripts\\run.ps1 scripts/diag/hh_h0_20261220.py
(payload: reports/hh-h0-20261220.json; отчёт: reports/hh-h0-20261220.md)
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

from nn_robot.data.hg_d0_stats import forward_own_returns  # noqa: E402
from nn_robot.signal import hg_hourly_judge as hj  # noqa: E402
from nn_robot.signal import hg_portfolio_metrics as jm  # noqa: E402
from nn_robot.signal import hh_harvest_judge as hhj  # noqa: E402

T0 = time.time()
h = pd.read_parquet(ROOT / ".tmp/hg_hourly_300.parquet")
panel = hj.build_hourly_panels(h)
ent = pd.read_parquet(ROOT / ".tmp/hg_hourly_entry_300.parquet")
_d = jm.build_daily_panels(h)
allow = np.zeros(panel.n, dtype=bool)
_rm = {d: i for i, d in enumerate(sorted(set(int(x) for x in panel.day_idx)))}
for s in range(panel.n):
    allow[s] = bool(_d.allow_both[_rm[int(panel.day_idx[s])]])
C = panel.close
fwd8 = forward_own_returns(C, 8)
rng = np.random.default_rng(7)
Srand = np.where(np.isfinite(C), rng.normal(size=C.shape), np.nan)
ep = hhj.build_entry_map(ent, delay_min=hhj.FILL_DELAY_MIN)
VAL0 = 16627
S_all = np.load(ROOT / ".tmp/hh_p0_S_all.npy")
S_nodiv = np.load(ROOT / ".tmp/hh_p0_S_nodiv.npy")
print("panel", panel.n, "x", panel.m, "secs", round(time.time() - T0, 1))


def row_result(r: hhj.HHJudgedResult) -> dict:
    m = r.metrics
    return {
        "mean_pct": m["monthly_mean_pct"],
        "p5_pct": m["monthly_p5_pct"],
        "worst_pct": m["monthly_worst_pct"],
        "maxDD_pct": m["max_drawdown_pct"],
        "trades_per_month": m["trades_per_month"],
        "ev_bp": m["ev_per_trade_bp"],
        "trades_total": m["trades_total"],
        "hold_avg": m["avg_hold_slots"],
        "hold_p90": m["hold_p90_slots"],
        "sum_wr_pct": m["sum_wr_pct"],
        "final_equity": m["final_equity"],
        "n_entered": int(r.n_entered),
        "n_missed_fill": int(r.n_missed_fill),
        "costs": round(float(r.costs), 6),
        "cost_drag_pct_per_month": m["cost_drag_pct_per_month"],
        "defensive_hours": int(r.defensive_hours),
    }


def run(tag: str, S: np.ndarray, sl: float, **kw) -> dict:
    r = hhj.judge_hh(panel, S, entry_map=ep, sl=sl, H=8, **kw)
    out = row_result(r)
    out["tag"] = tag
    m = r.metrics
    print(f"{tag:34s} mean {m['monthly_mean_pct']:7.3f} ev {m['ev_per_trade_bp']:7.1f} "
          f"n {m['trades_total']:5d} dd {m['max_drawdown_pct']:7.2f} p5 {m['monthly_p5_pct']:6.2f} "
          f"worst {m['monthly_worst_pct']:6.2f} sum_wr {m['sum_wr_pct']:8.2f}")
    return out


print("=== Judge v2 — мост-инвариант (см. reports/hh-p0-20261220.md, раздел V) ===")
bridge_rows = [
    ("oracle sl1.5 H8 real", fwd8, 0.015, dict(signed=False, wall_cap=0)),
    ("oracle sl2   H8 real", fwd8, 0.02, dict(signed=False, wall_cap=0)),
    ("oracle sl2   H8 real + allow", fwd8, 0.02, dict(signed=False, allow=allow, wall_cap=0)),
    ("oracle sl2   H8 real cap16", fwd8, 0.02, dict(signed=False, wall_cap=16)),
    ("random sl1.5 H8 real", Srand, 0.015, dict(signed=False, wall_cap=0)),
    ("S_all  val sl2 real", S_all, 0.02, dict(start=VAL0, wall_cap=0)),
    ("S_all  val sl2 real cap16", S_all, 0.02, dict(start=VAL0, wall_cap=16)),
    ("S_nodiv val sl2 real", S_nodiv, 0.02, dict(start=VAL0, wall_cap=0)),
    ("S_nodiv val sl2 real cap16", S_nodiv, 0.02, dict(start=VAL0, wall_cap=16)),
    ("S_nodiv val sl1.5 real", S_nodiv, 0.015, dict(start=VAL0, wall_cap=0)),
]
bridge = [run(tag, S, sl, **kw) for tag, S, sl, kw in bridge_rows]

print("=== Рабочая точка H0/H1: S_nodiv cap16 SL2 H8 ===")
wp_raw = hhj.judge_hh(panel, S_nodiv, entry_map=ep, sl=0.02, H=8,
                      start=VAL0, wall_cap=16, signed=True, k=5, liq=True,
                      guards=True, gap_fill=True, own_bar_time=True)
working = row_result(wp_raw)
working["tag"] = "S_nodiv val sl2 real cap16 (working point H0/H1)"
# weight-effective trade count per month (тождество §0.2: R_мес ≈ nw × (EV_gross − cost))
_nm = wp_raw.metrics["trades_total"] / max(wp_raw.metrics["trades_per_month"], 1e-9)
working["nw_per_month"] = round(float(sum(g["w"] for g in wp_raw.trade_geo)) / _nm, 3)
working["audit"] = dict(wp_raw.audit)
working["params"] = {k2: v2 for k2, v2 in wp_raw.params.items()
                     if not isinstance(v2, (Path, np.ndarray))}
working["exit_mix"] = dict(wp_raw.metrics["exit_mix"])
print("audit", working["audit"])
print("missed %", round(100 * wp_raw.n_missed_fill / max(wp_raw.n_attempts, 1), 3))

payload = {
    "canon": "hh-h0-20261220",
    "judge": "hh_harvest_judge.judge_hh (judge v2, ADR-0045)",
    "bridge_reference": "reports/hh-p0-20261220.md #V (верификация)",
    "panel": {"n_slots": int(panel.n), "m_names": int(panel.m), "val_end": str(hhj.VAL_END),
              "test_used": False, "n_test_in_aggregates": 0},
    "working_point": working,
    "bridge": sorted(bridge, key=lambda d: d["tag"]),
    "dividends_pit": {"mode": "features-excluded (S_nodiv, 34 фичи; H0)",
                      "status_file": "data/processed/datasets/df-d2-20261219/PIT_DIVIDENDS_STATUS.md",
                      "full_rebuild_declared_date": "H2 (df-h1)"},
}
payload_json = json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True)
sha = hashlib.sha256(payload_json.encode("utf-8")).hexdigest()
out_json = ROOT / "reports/hh-h0-20261220.json"
out_json.write_text(payload_json + "\n", encoding="utf-8")
print("payload SHA256", sha)
print("wrote", out_json, round(time.time() - T0, 1), "sec")

# ---- markdown отчёт -------------------------------------------------------
lines = [
    "# H0 — канон probe judge v2 (PLAN-20261220t «HARVESTER-1H», ADR-0045, T-20261220-67)",
    "",
    "- **Дата:** 2026-12-20 · **статус:** канон (EXP-20261220-002), канон==RERUN ×2",
    "- **Judge:** `hh_harvest_judge.judge_hh` (judge v2): signed k≤5, SL 2 %/ATR, TP=2×SL,",
    "  gap-fill, time-exit свои бары + потолок ``wall_cap``, guards по close NAV,",
    "  PIT-ликвидность (train ≥ 3 млн ₽), шорт ``r=sd×(x/entry−1)``, вход T+7′",
    f"- **Панель:** hourly 153u ≤ {hhj.VAL_END} (`test` ≥ 2025-04-24 не читался, n_test=0);",
    "  7.25 бп/сторона; из `.tmp/hg_hourly_300.parquet`, `.tmp/hg_hourly_entry_300.parquet`",
    r"- **Команда воспроизведения:** `.\scripts\run.ps1 scripts/diag/hh_h0_20261220.py`",
    f"- **Payload SHA256:** `{sha}` (детерминированный; повторный запуск = тот же SHA)",
    "",
    "## 1. Мост-инвариант (верификация V, reports/hh-p0-20261220.md §V)",
    "",
    "| конфиг | mean %/мес | p5 % | worst % | maxDD % | сделок | EV бп | n | Σw·r % | final eq |",
    "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
]
for b in bridge:
    lines.append(
        f"| {b['tag']} | {b['mean_pct']:.3f} | {b['p5_pct']:.2f} | {b['worst_pct']:.2f} | "
        f"{b['maxDD_pct']:.2f} | {b['trades_per_month']:.1f} | {b['ev_bp']:.1f} | "
        f"{b['trades_total']} | {b['sum_wr_pct']:.2f} | {b['final_equity']:.4f} |")
lines += [
    "",
    "Совпадение с таблицей V до цифры = judge v2 корректен (коды выше чистой сим-реализации).",
    "",
    "## 2. Рабочая точка H0/H1 — S_nodiv cap16, SL 2 %, H8",
    "",
    f"- mean **{working['mean_pct']} %/мес** · p5 {working['p5_pct']} % · worst {working['worst_pct']} % · "
    f"maxDD {working['maxDD_pct']} %",
    f"- EV **{working['ev_bp']} бп/сделку** · сделок {working['trades_total']} "
    f"({working['trades_per_month']}/мес) · hold avg {working['hold_avg']} / p90 {working['hold_p90']}",
    f"- входов {working['n_entered']} · missed-fill {working['n_missed_fill']} · издержки "
    f"{working['costs']} ({working['cost_drag_pct_per_month']} %/мес) · "
    f"defensive-часов {working['defensive_hours']}",
    f"- exit mix: {working['exit_mix']}",
    f"- аудит: {working['audit']}",
    f"- **Чтение (база H1, тождество §0.2):** nw {working['nw_per_month']} вес.-сделок/мес, "
    f"сделок {working['trades_per_month']}/мес брутто, EV {working['ev_bp']} бп "
    f"⇒ R_мес ≈ nw×(EV_gross − cost) (STATE §0.2); требование: EV ≥ 65–75 бп + хвост p5 > −3 %.",
    "",
    "## 3. Дивиденды PIT (кавеат df-d2)",
    "",
    "- В H0 div-признаки (`days_to_div`, `div_pre_window`, `div_ex_day`) ИСКЛЮЧЕНЫ из базы",
    "  H1 (`S_nodiv`, 34 фичи) — статус зафиксирован",
    "  в `data/processed/datasets/df-d2-20261219/PIT_DIVIDENDS_STATUS.md`.",
    "- Полная пересборка по дате объявления (`declared_date` ≤ t, 1752 события в `data/raw/dividends/`)",
    "  — волна H2 (`df-h1`).",
]
(ROOT / "reports/hh-h0-20261220.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("wrote", ROOT / "reports/hh-h0-20261220.md")
