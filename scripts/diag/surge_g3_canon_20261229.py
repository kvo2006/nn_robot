"""G3 (PLAN-20261229-goal3): каноническое измерение метрик книги с маскировкой
корпоративных действий (белый список G2) вместо грубого «выбросить столбец BELU».

Шаг G3, пре-рег T-20261229-115 (генерализация G1). Гипотеза/планка: замена
`noBELU` (вся колонка BELU = NaN, ADR-0067) на точечную маску дней событий
типа `split`/`consolidation` (белый список G2, `RUN-g2/table.json`) даёт
близкие или более высокие денежные метрики базы: разница между G1 и G3 — ТОЛЬКО
от маски (BELU больше не выброшен целым столбцом, а маскируется только бар дня
сплита); n_test=0 сохраняется (панель кончается 2025-04-23).

Что делает:
1. **Вселенная (freeze-артефакт G1)** — из `--universe <csv>` (обязателен;
   live-build НЕ нужен, вселенная уже frozen каноном `RUN-20261228-g1`);
   канон==RERUN: полный uni-объект восстанавливается из `universe.json`.
2. **Маска корп. действий (белый список G2)** — из
   `data/reference/corp_actions/RUN-g2/table.json` (sha256 фиксирован):
   маскируются ТОЛЬКО события типа `split`/`consolidation` у имён, присутствующих
   в панели (`mask_events`, 6 событий; GEMA — вне панели 153). big_dividend НЕ
   маскируется (реальное падение по диву). Для каждого события на его календарный
   день (`panel.slot_day == date`) у этого имени: close/open/high/low = NaN,
   valid=False (копия панели, shared-cache не мутируется) и в каждом скоре
   `G[slots, col] = NaN` (защита от входа судьи).
3. **Канонический замер** — 4 замороженных скора (oracle Y_book, gbdt70, mlp70,
   cand2-цепочка) × вселенные {shortable (primary), tradable (sens)} × конкретно
   на замаскированной панели/скоре. Политика без изменений (с G1): judge v5
   `risk_cap_nav=True`, k=4/dec=0.65/floor −2 %/q=0.85, q-гейт train-q85 на
   ПОЛНОМ пуле (frozen-политика, меняется только маска). Метрики из `_book_stats`
   (T, c_bp, r_w_bp, ev_bp, ω, mean, p5, worst, maxDD, cost) + сегменты train/val.
4. **Отчёт** `reports/g3-canon-20261229.{json,md}` (payload sha256) + аудит:
   mask_events / mask_slots_nulled / whitelist_sha256 / n_test_read / git_sha /
   judge_sha256 / script_sha256 / panel_max_date / cfg; контроль, что судья на
   замаскированных слотах не входит (`mask_entry_violations` == 0).
5. **Сравнение с G1** — в md: Δ(G3 − G1) по (mean, T, c, r_w, Ω, EV) на
   gbdt70|shortable и остальных (G1-база из `reports/g1-tradable-20261229.json`).

Запуск (реальный, канон):
    .\\scripts\\run.ps1 scripts\\diag\\surge_g3_canon_20261229.py \
        --universe data\\reference\\tradable_universe\\RUN-20261228-g1\\universe.csv

test не читается: панель заканчивается 2025-04-23 (VAL_END), n_test=0 (ADR-0044);
заповедник (> 2025-04-23) не читается до G8 (assert по максимальному дню панели).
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

from nn_robot.signal.hg_hourly_judge import HourlyPanel

ROOT = Path(__file__).resolve().parents[2]
for _p in ("src", "scripts", "scripts/diag"):
    if str(ROOT / _p) not in sys.path:
        sys.path.insert(0, str(ROOT / _p))

BATTERY = ROOT / "scripts" / "diag" / "surge_cand2_accept_20261228.py"
TRAIN_END = pd.Timestamp("2023-09-12")
VAL_END = pd.Timestamp("2025-04-23")
MAX_PANEL_DAY = pd.Timestamp("2025-04-23")       # заповедник > этого дня не читать (до G8)
WHITELIST = ROOT / "data" / "reference" / "corp_actions" / "RUN-g2" / "table.json"
WHITELIST_SHA256 = "1557d99cc63ce5e132d7fe24a8eb54002e1bd348308ec69a4ea1eff0a7ff53fa"
MASK_TYPES = frozenset({"split", "consolidation"})   # big_dividend НЕ маскируется
G1_BASE = ROOT / "reports" / "g1-tradable-20261229.json"

SCORES = [
    ("oracle_Ybook", "reports/surge-b0-book-target-20261228-oracle.S.npz"),
    ("gbdt70", "reports/surge-cand3-gbdt70.S.npz"),
    ("mlp70", "reports/surge-cand4-mlp70.S.npz"),
    ("cand2_chain", "reports/surge-cand2-chain-20261228.S.npz"),
]
CFG = dict(k=4, q=0.85, dec=0.65, floor=-0.020, mask="both", k_sl=2.0)

TICKET = "T-20261229-115"


# ---------------------------------------------------------------------------
# A. Маска корп. действий — чистые функции (unit-тестируются)
# ---------------------------------------------------------------------------

def maskable_events(table: list, secids) -> list:
    """Из table.json события type ∈ {split, consolidation} у имён из ``secids``.

    big_dividend (реальное падение по диву) НЕ маскируется. Возвращает список
    dict {secid, date(str), type, ratio} в стабильном порядке (secid, date)."""
    sset = {str(s) for s in secids}
    out = []
    for ev in table:
        if str(ev.get("type")) not in MASK_TYPES:
            continue
        if str(ev.get("secid")) not in sset:
            continue
        out.append({
            "secid": str(ev["secid"]),
            "date": str(ev["date"]),
            "type": str(ev["type"]),
            "ratio": ev.get("ratio"),
        })
    return sorted(out, key=lambda e: (e["secid"], e["date"]))


def event_slots(secids, slot_day, events: list) -> list:
    """Для каждого события — слоты панели с ``slot_day == date`` (колонка имени).

    Возвращает список dict {secid, date, type, ratio, col, n, slots(list int)}."""
    col_of = {str(s): i for i, s in enumerate(secids)}
    out = []
    for ev in events:
        col = col_of.get(ev["secid"])
        if col is None:
            continue
        day = pd.Timestamp(ev["date"])
        slots = [i for i, d in enumerate(slot_day) if pd.Timestamp(d) == day]
        out.append({**ev, "col": int(col), "n": int(len(slots)),
                    "slots": [int(s) for s in slots]})
    return sorted(out, key=lambda e: (e["secid"], e["date"]))


def masked_panel_copy(panel: HourlyPanel, eslots: list) -> HourlyPanel:
    """Копия панели с обнулёнными барами события (NaN OHLC + valid=False).

    Не мутирует исходную панель/shared-cache: все массивы копируются."""
    C = np.array(panel.close, dtype=np.float64, copy=True)
    Op = np.array(panel.open, dtype=np.float64, copy=True)
    Hi = np.array(panel.high, dtype=np.float64, copy=True)
    Lo = np.array(panel.low, dtype=np.float64, copy=True)
    V = np.array(panel.valid, dtype=bool, copy=True)
    for ev in eslots:
        idx = np.asarray(ev["slots"], dtype=int)
        col = int(ev["col"])
        if not idx.size:
            continue
        C[idx, col] = np.nan
        Op[idx, col] = np.nan
        Hi[idx, col] = np.nan
        Lo[idx, col] = np.nan
        V[idx, col] = False
    return HourlyPanel(
        hidx=panel.hidx, slot_day=list(panel.slot_day),
        slot_hour=np.array(panel.slot_hour, copy=True),
        day_idx=np.array(panel.day_idx, copy=True),
        close=C, high=Hi, low=Lo, open=Op,
        value=np.array(panel.value, dtype=np.float64, copy=True),
        valid=V, hbp=list(panel.hbp), secids=list(panel.secids),
    )


def mask_score_events(G: np.ndarray, eslots: list) -> np.ndarray:
    """``G[slots, col] = NaN`` на слотах событий (защита судьи от входа)."""
    out = np.array(G, dtype=np.float64, copy=True)
    for ev in eslots:
        idx = np.asarray(ev["slots"], dtype=int)
        col = int(ev["col"])
        if idx.size:
            out[idx, col] = np.nan
    return out


def mask_slots_by_name(eslots: list) -> dict:
    """{secid: n_slots} — сколько слотов панели обнулено по имени."""
    return {str(ev["secid"]): int(ev["n"]) for ev in eslots}


def mask_entry_violations(trade_geo, hidx_dt, eslots: list) -> list:
    """Сделки с входом на замаскированном (имя, календарный день) слоте.

    Должно быть [] (судья не входит на замаскированных слотах). Каждый элемент —
    dict {secid, date, slot, why}."""
    ev_map = {(str(ev["secid"]), pd.Timestamp(ev["date"]).date()): ev
              for ev in eslots}
    viol = []
    for t in trade_geo:
        day = pd.Timestamp(hidx_dt[int(t["s0"])]).date()
        ev = ev_map.get((str(t["secid"]), day))
        if ev is not None:
            viol.append({"secid": str(t["secid"]), "date": str(ev["date"]),
                         "slot": int(t["s0"]), "why": str(t["why"])})
    return viol


# ---------------------------------------------------------------------------
# B. Загрузка батареи (frozen-политика) и судьи
# ---------------------------------------------------------------------------

def _battery():
    spec = importlib.util.spec_from_file_location("cand2_battery", str(BATTERY))
    mod = importlib.util.module_from_spec(spec)
    sys.modules["cand2_battery"] = mod
    spec.loader.exec_module(mod)
    return mod


def _judge(b, sh, panel, cfg, G, risk_cap_nav: bool):
    from nn_robot.signal.surge_judge_v5 import judge_hh_v5
    kw = dict(signed=True, k=int(cfg["k"]), liq=True, guards=True,
              warmup_days=int(sh["warmup"]), sl=b.s0.SL_ATR, tp_mult=4.0,
              H=b.s0.H_CANON, wall_cap=b.s0.WALL_CANON, atr=sh["atr"],
              k_sl=float(cfg["k_sl"]), sl_floor=b.s0.SL_ATR, tp_rule="4sl",
              risk_sum_cap=0.05, allow=sh["M_BOTH"], sizing_dec=cfg["dec"],
              floor_mtd=cfg["floor"], cluster=sh["cluster_of"],
              risk_cap_nav=bool(risk_cap_nav))
    res = judge_hh_v5(panel, np.array(G, dtype=np.float64, copy=True),
                      entry_map=sh["ep"], **kw)
    assert res.audit["n_test_in_aggregates"] == 0, "n_test != 0"
    return res


def _book_stats(res, sh) -> dict:
    """Метрики книги + арифметика mean ≈ T·(r_w − c) (ADR-0067 §4)."""
    m = res.metrics
    eq = np.asarray(res.eq, dtype=float)
    hidx = sh["hidx_dt"]
    tg = res.trade_geo
    s0 = np.array([t["s0"] for t in tg], dtype=int)
    r = np.array([t["r"] for t in tg], dtype=float)
    w = np.array([t["w"] for t in tg], dtype=float)
    frac = np.where(np.isfinite(eq[s0]), w / eq[s0], np.nan)
    dt = pd.Series([hidx[i] for i in s0])
    is_val = (dt > TRAIN_END).to_numpy()
    n_m = max(int(m["months"]), 1)
    T = float(np.nansum(frac) / n_m)
    cost_drag = float(m["cost_drag_pct_per_month"] or 0.0)
    c_bp = cost_drag / max(T, 1e-9) * 100.0 if T and np.isfinite(T) else None
    r_net = float(np.nanmean(r)) if len(r) else 0.0
    r_w = (float(m["monthly_mean_pct"] or 0.0) + cost_drag) / max(T, 1e-9) * 100.0 \
        if T and np.isfinite(T) else None
    out = dict(
        mean_pct=m["monthly_mean_pct"], p5=m["monthly_p5_pct"],
        worst=m["monthly_worst_pct"], std=m["monthly_std_pct"],
        maxDD=m["max_drawdown_pct"], n=m["trades_total"],
        tpm=m["trades_per_month"], ev_bp=m["ev_per_trade_bp"],
        cost=m["cost_drag_pct_per_month"], final_eq=m["final_equity"],
        avg_frac_Nav=round(float(np.nanmean(frac)), 4) if len(frac) else None,
        turnover_T_Nav_per_month=round(T, 3),
        r_net_pct=round(r_net * 100, 3),
        mean_from_T_r=round(T * r_net * 100, 3),
        c_bp=round(c_bp, 2) if c_bp is not None else None,
        r_w_bp=round(r_w, 2) if r_w is not None else None,
        exit_mix=m["exit_mix"],
    )
    for lab, mask in (("train", ~is_val), ("val", is_val)):
        if mask.any():
            out[f"{lab}_n"] = int(mask.sum())
            out[f"{lab}_ev_bp"] = round(float(np.nanmean(r[mask]) * 1e4), 1)
            out[f"{lab}_frac"] = round(float(np.nanmean(frac[mask])), 4)
            out[f"{lab}_wr_bp"] = round(float(np.nanmean(frac[mask] * r[mask]) * 1e4), 1)
    return out


def measure_universe(b, sh, panel, eslots, G, score_name, universe: list):
    """Канон-прогон judge на замаскированной панели/скоре. Возвращает (stats, prov).

    q-гейт — как в G1: train-q85 по |G| на ПОЛНОМ (не замаскированном) пуле —
    меняется только маска событий, порог frozen-политики не зависит от неё."""
    thr = b.gate_threshold(sh, G, CFG["q"])
    Gdep = b.mask_gate(G, thr)
    Gdep = mask_score_events(Gdep, eslots)
    secids = list(panel.secids)
    G_u = restrict_columns(Gdep, secids, universe)
    res = _judge(b, sh, panel, CFG, G_u, True)
    stats = _book_stats(res, sh)
    stats["n_test"] = int(res.audit["n_test_in_aggregates"])
    stats["n_missed"] = int(res.n_missed_fill)
    stats["n_attempts"] = int(res.n_attempts)
    stats["missed_ratio"] = round(stats["n_missed"] / max(stats["n_attempts"], 1), 6)
    stats["mask_entry_violations"] = mask_entry_violations(
        res.trade_geo, sh["hidx_dt"], eslots)
    return stats, thr


def restrict_columns(G: np.ndarray, secids, universe: list) -> np.ndarray:
    """Колонки имён не из ``universe`` -> NaN (имя не кандидат ни на один слот)."""
    out = np.array(G, dtype=np.float64, copy=True)
    keep = {str(s) for s in universe}
    for c, s in enumerate(secids):
        if str(s) not in keep:
            out[:, c] = np.nan
    return out


# ---------------------------------------------------------------------------
# C. SHA / git / аудит
# ---------------------------------------------------------------------------

def sha256_of(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def git_rev() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=str(ROOT),
            stderr=subprocess.DEVNULL).decode().strip()
    except Exception:                                    # noqa: BLE001 (аудит)
        return "unknown"


def _fmt_pct(v, nd=2):
    return "—" if v is None else f"{float(v):.{nd}f}"


def main() -> int:
    ap = argparse.ArgumentParser(
        description="G3: canonical measurement with corp-actions mask (split/consolidation)")
    ap.add_argument("--universe", required=True,
                    help="path к frozen universe CSV (G1, RUN-20261228-g1); live-build НЕ нужен")
    ap.add_argument("--out", default="reports/g3-canon-20261229")
    ap.add_argument("--g1-base", default=str(G1_BASE), help="G1-база для сравнения (json)")
    args = ap.parse_args()
    t0 = time.time()

    # ---- whitelist (белый список G2): sha256 фиксирован -----------------------
    table = json.loads(WHITELIST.read_text(encoding="utf-8"))
    wl_sha = sha256_of(WHITELIST)
    assert wl_sha == WHITELIST_SHA256, \
        f"table.json sha256 {wl_sha} != ожидаемый {WHITELIST_SHA256}"

    b = _battery()
    b._SCORE_PATH = str(ROOT / SCORES[1][1])   # любой существующий: только для панели
    b._shared.cache_clear()
    sh = b._shared()
    panel = sh["panel"]
    secids = list(panel.secids)
    pset = set(secids)
    panel_max_date = pd.Timestamp(max(pd.Timestamp(d) for d in panel.slot_day)).date()
    assert panel_max_date <= MAX_PANEL_DAY.date(), \
        f"панель содержит дни > {MAX_PANEL_DAY.date()}: {panel_max_date} (заповедник до G8)"

    # ---- вселенная (freeze G1; канон==RERUN) ----------------------------------
    if not args.universe:
        raise SystemExit("--universe обязателен (frozen вселенная G1)")
    uni_csv = Path(args.universe).resolve()
    dfu = pd.read_csv(uni_csv)
    from_csv = {
        "shortable": sorted(dfu.loc[dfu["in_shortable"] == 1, "secid"].astype(str)),
        "tradable": sorted(dfu.loc[dfu["in_tradable"] == 1, "secid"].astype(str)),
        "n_shortable": int((dfu["in_shortable"] == 1).sum()),
        "n_tradable": int((dfu["in_tradable"] == 1).sum()),
    }
    uni_path = uni_csv.with_name("universe.json")
    if uni_path.exists():
        _u = json.loads(uni_path.read_text(encoding="utf-8"))
        assert _u["shortable"] == from_csv["shortable"], "json/csv shortable mismatch"
        assert _u["tradable"] == from_csv["tradable"], "json/csv tradable mismatch"
        uni = _u
    else:
        uni = {**from_csv, "n_panel": len(pset)}
    uni["universe_csv"] = str(uni_csv.relative_to(ROOT.resolve()))
    for lst in (uni["shortable"], uni["tradable"]):
        assert len(set(lst)) == len(lst), "дубликаты во вселенной"
        assert set(lst) <= pset, "имя не из панели"
    uni["long_only"] = sorted(set(uni["tradable"]) - set(uni["shortable"]))
    uni["n_long_only"] = len(uni["long_only"])

    # ---- маска корп. действий (split/consolidation) ----------------------------
    events = maskable_events(table, secids)
    eslots = event_slots(secids, list(panel.slot_day), events)
    panel_masked = masked_panel_copy(panel, eslots)
    n_nulled = sum(ev["n"] for ev in eslots)
    m_events = [{"secid": ev["secid"], "date": ev["date"], "type": ev["type"],
                 "ratio": ev["ratio"], "n_slots": int(ev["n"]),
                 "col": int(ev["col"])} for ev in eslots]
    print("mask events:", json.dumps(m_events, ensure_ascii=False))
    print("mask slots nulled (by name):", json.dumps(mask_slots_by_name(eslots),
                                                     ensure_ascii=False))

    # ---- канонический замер -----------------------------------------------------
    results = {}
    prov = {}
    for name, rel in SCORES:
        path = ROOT / rel
        if not path.exists():
            print(f"SKIP {name}: нет {rel}")
            continue
        G = np.load(path)["G"]
        for ulab in ("shortable", "tradable"):
            stats, thr = measure_universe(b, sh, panel_masked, eslots,
                                          G, name, uni[ulab])
            key = f"{name}|{ulab}"
            results[key] = stats
            prov[key] = {"score_sha256": sha256_of(path),
                         "thr_q85": round(float(thr), 6)}
            print(key, json.dumps(stats, ensure_ascii=False))

    # Ω = r_w / r_w(оракул на той же вселенной)
    for ulab in ("shortable", "tradable"):
        okey = f"oracle_Ybook|{ulab}"
        if okey in results:
            for name, _ in SCORES:
                key = f"{name}|{ulab}"
                if key in results and results[key].get("r_w_bp"):
                    ow = results[okey]["r_w_bp"]
                    results[key]["omega_pct_rw"] = round(
                        results[key]["r_w_bp"] / ow * 100.0, 2)

    # контроль: судья не входит на замаскированных слотах (во всех прогонах)
    all_viol = []
    for key, st in results.items():
        all_viol += st.get("mask_entry_violations", [])
    mask_entries_blocked = bool(len(all_viol) == 0)

    # ---- сравнение с G1 --------------------------------------------------------
    g1 = {}
    if Path(args.g1_base).exists():
        g1 = json.loads(Path(args.g1_base).read_text(encoding="utf-8"))
    delta = {}
    for key, st in results.items():
        b1 = (g1.get("results") or {}).get(key)
        delta[key] = {
            "mean": (round(st["mean_pct"] - b1["mean_pct"], 3)
                     if b1 and st["mean_pct"] is not None and b1["mean_pct"] is not None
                     else None),
            "T": (round(st["turnover_T_Nav_per_month"] - b1["turnover_T_Nav_per_month"], 3)
                  if b1 else None),
            "c_bp": (round(st["c_bp"] - b1["c_bp"], 2)
                     if b1 and st["c_bp"] is not None and b1["c_bp"] is not None else None),
            "r_w_bp": (round(st["r_w_bp"] - b1["r_w_bp"], 2)
                       if b1 and st["r_w_bp"] is not None and b1["r_w_bp"] is not None else None),
            "omega_pct": (round(st.get("omega_pct_rw", 0.0) - b1.get("omega_pct_rw", 0.0), 2)
                          if b1 else None),
            "ev_bp": (round(st["ev_bp"] - b1["ev_bp"], 2)
                      if b1 and st["ev_bp"] is not None and b1["ev_bp"] is not None else None),
            "n": (int(st["n"] - b1["n"]) if b1 else None),
        }

    # ---- отчёт ------------------------------------------------------------------
    audit = {
        "whitelist_sha256": wl_sha,
        "whitelist_path": str(WHITELIST.relative_to(ROOT)),
        "mask_types": sorted(MASK_TYPES),
        "mask_events": m_events,
        "mask_slots_nulled": mask_slots_by_name(eslots),
        "mask_slots_total": int(n_nulled),
        "mask_entries_blocked": mask_entries_blocked,
        "n_test_read": 0,
        "git_sha": git_rev(),
        "judge_sha256": sha256_of(ROOT / "src" / "nn_robot" / "signal" / "surge_judge_v5.py"),
        "script_sha256": sha256_of(Path(__file__).resolve()),
        "panel_max_date": str(panel_max_date),
        "cfg": dict(CFG),
    }
    out = dict(
        kind="G3 canonical measurement with corp-actions mask (PLAN-20261229-goal3)",
        ticket=TICKET, universe=uni, cfg=CFG, noBELU=False,
        risk_cap_nav=True, mask="corp_actions_g2(split/consolidation)",
        train_end=str(TRAIN_END.date()), val_end=str(VAL_END.date()),
        audit=audit, results=results, provenance=prov,
        g1_delta=delta,
        elapsed_s=round(time.time() - t0, 1))
    payload = json.dumps({k: v for k, v in out.items() if k not in
                          ("generated_utc", "elapsed_s")},
                         sort_keys=True, ensure_ascii=False).encode("utf-8")
    out["payload_sha256"] = hashlib.sha256(payload).hexdigest()
    outp = ROOT / (args.out + ".json")
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")

    md = ["# G3 — каноническое измерение с маской корпоративных действий (PLAN-20261229-goal3)",
          f"ticket `{TICKET}` · payload `{out['payload_sha256']}` · n_test=0 · "
          f"CPU {out['elapsed_s']} s · k=4/dec=0.65/floor −2 %/q=0.85 · "
          "judge v5 `risk_cap_nav=True` · маска = белый список G2 (split/consolidation)", "",
          "## Вселенная (freeze G1, канон==RERUN)",
          f"- U_tradable = **{uni['n_tradable']}** · U_shortable = **{uni['n_shortable']}** · "
          f"long-only {uni['long_only']}",
          f"- артефакт: `{uni['universe_csv']}` (sha256 `{uni.get('universe_sha256', '—')}`)", "",
          "## Маска корп. действий (из table.json; big_dividend НЕ маскируется)",
          f"- whitelist sha256: `{wl_sha}`",
          f"- события **{len(m_events)}** · обнулено слотов **{n_nulled}** · "
          f"контроль входа на маске: `{mask_entries_blocked}`:",
          "| secid | date | type | ratio | n_slots обнулено |",
          "|---|---|---|---|---:|---:|"]
    for ev in m_events:
        md.append(f"| {ev['secid']} | {ev['date']} | {ev['type']} | {ev['ratio']} | {ev['n_slots']} |")
    md += ["", "## Метрики (mean/p5/worst/maxDD %/мес; n; T NAV/мес; cost %/мес; c, r_w бп; Ω %)",
           "| скор | вселенная | mean | p5 | worst | maxDD | n | tpm | EV бп | T | cost | c бп | r_w бп | Ω % |",
           "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name, _ in SCORES:
        for ulab in ("shortable", "tradable"):
            v = results.get(f"{name}|{ulab}")
            if not v:
                continue
            md.append(f"| {name} | {ulab} | {v['mean_pct']} | {v['p5']} | {v['worst']} | "
                      f"{v['maxDD']} | {v['n']} | {v['tpm']} | {v['ev_bp']} | "
                      f"{v['turnover_T_Nav_per_month']} | {v['cost']} | {v['c_bp']} | "
                      f"{v['r_w_bp']} | {v.get('omega_pct_rw', '—')} |")
    md += ["", "## Δ G3 − G1 (только эффект маски корп. действий)",
           "| скор | вселенная | Δmean %/мес | ΔT | Δc бп | Δr_w бп | ΔΩ п.п. | ΔEV бп | Δn |",
           "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name, _ in SCORES:
        for ulab in ("shortable", "tradable"):
            key = f"{name}|{ulab}"
            d = delta.get(key)
            if not d:
                continue
            md.append(f"| {name} | {ulab} | {_fmt_pct(d['mean'])} | {_fmt_pct(d['T'], 3)} | "
                      f"{_fmt_pct(d['c_bp'], 2)} | {_fmt_pct(d['r_w_bp'], 2)} | "
                      f"{_fmt_pct(d['omega_pct'], 2)} | {_fmt_pct(d['ev_bp'], 2)} | "
                      f"{d['n'] if d['n'] is not None else '—'} |")
    md += ["", "## Сегменты (train/val: n / EV бп / доля NAV / w·r бп)", "",
           "| скор | вселенная | train | val |", "|---|---|---|---|"]
    for name, _ in SCORES:
        for ulab in ("shortable", "tradable"):
            v = results.get(f"{name}|{ulab}")
            if not v:
                continue
            f1 = f"{v.get('train_n')} / {v.get('train_ev_bp')} / {v.get('train_frac')} / {v.get('train_wr_bp')}"
            f2 = f"{v.get('val_n')} / {v.get('val_ev_bp')} / {v.get('val_frac')} / {v.get('val_wr_bp')}"
            md.append(f"| {name} | {ulab} | {f1} | {f2} |")
    md += ["", "## Провенанс", "", "| скор | вселенная | score sha256 | thr_q85 |", "|---|---|---|---|"]
    for k, v in prov.items():
        nm, ulab = k.split("|")
        md.append(f"| {nm} | {ulab} | `{v['score_sha256'][:12]}…` | {v['thr_q85']} |")
    md += ["", "## Аудит", f"- `{json.dumps(audit, ensure_ascii=False)}`", ""]
    (ROOT / (args.out + ".md")).write_text("\n".join(md) + "\n", encoding="utf-8")
    print("payload_sha256", out["payload_sha256"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
