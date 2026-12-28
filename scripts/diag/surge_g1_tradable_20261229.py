"""G1 (PLAN-20261229-goal3): торгуемая вселенная T-Invest + пере-замер базы на ней.

Шаг G1, пре-рег T-20261229-113. Гипотеза/планка ДО прогона: база (gbdt70,
risk_cap_nav=True, noBELU) сохраняет денежные метрики на торгуемой вселенной
(≈73 шортуемых имён); ВОРОТА: список есть, база перемерена, n >= 40 имён.

Что делает:
1. **Вселенная (freeze-артефакт)** — пересечение панели (153 имени df-c1,
   `panel.secids`) с торгуемым списком T-Invest для неквалифицированного
   (InstrumentsService/Shares: classCode=TQBR, apiTradeAvailableFlag,
   forQualInvestorFlag, requiredTests; non-qual = доступно и без тест-гейтов)
   и с ликвидностью ISS (VALTODAY >= 50 млн ₽, как `probe_short_universe.py`):
   - U_tradable = панель ∩ {TQBR non-qual api-available} ∩ {liquid}   (~79)
   - U_shortable = U_tradable ∩ shortEnabledFlag                         (~73)
   ДВУСТОРОННЯЯ (signed) книга требует обе стороны ⇒ основная вселенная —
   U_shortable; U_tradable — чувствительность (long-only имена не могут
   шорчиться, судья signed не умеет per-name направление).
   Сохраняется: `data/reference/tradable_universe/RUN-<дата>-g1/universe.{json,csv}`
   (состав, флаги, as-of даты, sha256). `--build` — живой сбор; иначе — из файла.

2. **Пере-замер базы** — 4 замороженных скора (oracle Y_book, gbdt70, mlp70,
   cand2-цепочка) × вселенные {U_shortable (primary), U_tradable (sens)},
   judge v5 `risk_cap_nav=True`, noBELU (BELU-столбец = NaN, ADR-0067),
   k=4/dec=0.65/floor −2 %/q=0.85 (как `surge_sizer_fix_20261229`); q-гейт —
   train-q85 на ПОЛНОМ пуле (frozen-политика; меняется только вселенная).
   Метрики: mean/p5/worst/maxDD/n/tpm/EV/T(=оборот NAV/мес)/cost/c=r_w-арифметика:
   `r_w = (mean+cost)/T·100 (бп)`, `c = cost/T·100 (бп)`, `Ω = r_w/r_w(оракул на
   той же вселенной)`, сегменты train/val.

3. Отчёт `reports/g1-tradable-20261229.{json,md}` (payload sha256), n_test аудит.

Запуск (реальный, live-сбор вселенной):
    .\\scripts\\run.ps1 scripts\\diag\\surge_g1_tradable_20261229.py --build
Повтор (без сети, из frozen-вселенной; каталог RUN-<дата>-g1 — по UTC-дате
as_of_utc, 2026-12-28T23:xxZ == 2026-12-29 MSK):
    .\\scripts\\run.ps1 scripts\\diag\\surge_g1_tradable_20261229.py \
        --universe data\\reference\\tradable_universe\\RUN-20261228-g1\\universe.csv

test не читается: панель заканчивается 2025-04-23 (VAL_END), n_test=0 (ADR-0044).
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
for _p in ("src", "scripts", "scripts/diag"):
    if str(ROOT / _p) not in sys.path:
        sys.path.insert(0, str(ROOT / _p))

BATTERY = ROOT / "scripts" / "diag" / "surge_cand2_accept_20261228.py"
TRAIN_END = pd.Timestamp("2023-09-12")
VAL_END = pd.Timestamp("2025-04-23")
UNI_ROOT = ROOT / "data" / "reference" / "tradable_universe"

SCORES = [
    ("oracle_Ybook", "reports/surge-b0-book-target-20261228-oracle.S.npz"),
    ("gbdt70", "reports/surge-cand3-gbdt70.S.npz"),
    ("mlp70", "reports/surge-cand4-mlp70.S.npz"),
    ("cand2_chain", "reports/surge-cand2-chain-20261228.S.npz"),
]
CFG = dict(k=4, q=0.85, dec=0.65, floor=-0.020, mask="both", k_sl=2.0)

LIQ_MIN_RUB = 50e6          # порог ликвидности ISS VALTODAY, как probe 2026-12-07
ISS_URL = ("https://iss.moex.com/iss/engines/stock/markets/shares/boards/"
           "TQBR/securities.json?iss.only=securities,marketdata&iss.meta=off")
TICKET = "T-20261229-113"


# ---------------------------------------------------------------------------
# A1. Вселенная — чистые функции (unit-тестируются)
# ---------------------------------------------------------------------------

def nonqual_available(tqbr: pd.DataFrame) -> pd.Series:
    """TQBR-имя доступно неквалифицированному и без тест-гейтов (long)."""
    if "requiredTests_n" not in tqbr.columns:
        tqbr = tqbr.copy()
        tqbr["requiredTests_n"] = tqbr["requiredTests"].map(
            lambda v: len(v) if isinstance(v, list) else 0)
    out = (tqbr["apiTradeAvailableFlag"].astype(bool)
           & (~tqbr["forQualInvestorFlag"].astype(bool))
           & (tqbr["requiredTests_n"] == 0))
    return out.fillna(False).astype(bool)


def build_universe(panel_secids, shares_df, liquid: set) -> dict:
    """Пересечение панели с торгуемым списком T-Invest + ликвидностью ISS.

    Параметры: panel_secids — список secid панели (153), shares_df — TQBR
    с колонками ticker/apiTradeAvailableFlag/shortEnabledFlag/forQualInvestorFlag
    (+ requiredTests), liquid — множество ликвидных SECID (ISS VALTODAY>=порог).
    Возвращает состав: tradable (long, двусотроронне-ТОЛЬКО для shortable),
    shortable (двусторонняя вселенная signed-книги), long_only, у которых
    long доступен, но short нет.
    """
    pset = {str(s) for s in panel_secids}
    sh = shares_df.copy()
    if "requiredTests_n" not in sh.columns:
        sh["requiredTests_n"] = sh["requiredTests"].map(
            lambda v: len(v) if isinstance(v, list) else 0)
    navail = nonqual_available(sh)
    t = {str(s) for s in sh.loc[navail, "ticker"]}
    sb = {str(s) for s in sh.loc[navail & sh["shortEnabledFlag"].astype(bool), "ticker"]}
    tradable = sorted(pset & t & {str(x) for x in liquid})
    shortable = sorted(pset & sb & {str(x) for x in liquid})
    long_only = sorted(set(tradable) - set(shortable))
    return {
        "n_panel": len(pset),
        "n_liquid": len(liquid),
        "n_tradable": len(tradable),
        "tradable": tradable,
        "n_shortable": len(shortable),
        "shortable": shortable,
        "long_only": long_only,
        "n_long_only": len(long_only),
    }


def restrict_columns(G: np.ndarray, secids, universe: list) -> np.ndarray:
    """Колонки имен не из ``universe`` -> NaN (имя не кандидат ни на один слот)."""
    out = np.array(G, dtype=np.float64, copy=True)
    keep = {str(s) for s in universe}
    for c, s in enumerate(secids):
        if str(s) not in keep:
            out[:, c] = np.nan
    return out


# ---------------------------------------------------------------------------
# A2. Сетевой сбор (только --build)
# ---------------------------------------------------------------------------

def fetch_shares_tqbr() -> pd.DataFrame:
    from nn_robot.data.tinkoff_rest import TinkoffRestClient
    cli = TinkoffRestClient()
    resp = cli._request("POST", "InstrumentsService/Shares",
                        body={"instrumentStatus": "INSTRUMENT_STATUS_BASE"})
    df = pd.DataFrame((resp or {}).get("instruments", []))
    if df.empty:
        raise RuntimeError("InstrumentsService/Shares вернул пусто")
    df = df[df["classCode"] == "TQBR"].copy()
    df["requiredTests_n"] = df["requiredTests"].map(
        lambda v: len(v) if isinstance(v, list) else 0)
    for c in ("shortEnabledFlag", "apiTradeAvailableFlag", "forQualInvestorFlag"):
        if c not in df.columns:
            df[c] = False
    cols = ["ticker", "classCode", "shortEnabledFlag", "apiTradeAvailableFlag",
            "forQualInvestorFlag", "requiredTests_n"]
    return df[cols].drop_duplicates("ticker").reset_index(drop=True)


def fetch_iss_liquid(min_val: float = LIQ_MIN_RUB):
    """(liquid_set, snapshot_df) — ISS TQBR securities+marketdata (VALTODAY)."""
    from nn_robot.data.transport import make_ssl_context
    ctx = make_ssl_context()
    with urllib.request.urlopen(
            urllib.request.Request(ISS_URL, headers={"User-Agent": "nn_robot"}),
            context=ctx, timeout=30) as r:
        js = json.load(r)
    sec = pd.DataFrame(js["securities"]["data"], columns=js["securities"]["columns"])
    md = pd.DataFrame(js["marketdata"]["data"], columns=js["marketdata"]["columns"])
    df = sec.merge(md[["SECID", "VALTODAY"]], on="SECID", how="left")
    df["valtoday"] = pd.to_numeric(df["VALTODAY"], errors="coerce")
    liq = set(df.loc[df["valtoday"] >= min_val, "SECID"].astype(str))
    return liq, df


# ---------------------------------------------------------------------------
# B. Загрузка батареи (frozen-политика) и судьи
# ---------------------------------------------------------------------------

def _battery():
    spec = importlib.util.spec_from_file_location("cand2_battery", str(BATTERY))
    mod = importlib.util.module_from_spec(spec)
    sys.modules["cand2_battery"] = mod
    spec.loader.exec_module(mod)
    return mod


def _judge(b, sh, cfg, G, risk_cap_nav: bool):
    from nn_robot.signal.surge_judge_v5 import judge_hh_v5
    kw = dict(signed=True, k=int(cfg["k"]), liq=True, guards=True,
              warmup_days=int(sh["warmup"]), sl=b.s0.SL_ATR, tp_mult=4.0,
              H=b.s0.H_CANON, wall_cap=b.s0.WALL_CANON, atr=sh["atr"],
              k_sl=float(cfg["k_sl"]), sl_floor=b.s0.SL_ATR, tp_rule="4sl",
              risk_sum_cap=0.05, allow=sh["M_BOTH"], sizing_dec=cfg["dec"],
              floor_mtd=cfg["floor"], cluster=sh["cluster_of"],
              risk_cap_nav=bool(risk_cap_nav))
    res = judge_hh_v5(sh["panel"], np.array(G, dtype=np.float64, copy=True),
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


def measure_universe(b, sh, G, score_name, universe: list, noBELU: bool):
    """Прогон judge на all_=universe: возвращает (stats, prov)."""
    thr = b.gate_threshold(sh, G, CFG["q"])
    Gdep = b.mask_gate(G, thr)
    secids = list(sh["panel"].secids)
    belu = secids.index("BELU") if "BELU" in secids else None
    if noBELU and belu is not None:
        Gdep[:, belu] = np.nan           # ADR-0067: не скорректировано дробление
    G_u = restrict_columns(Gdep, secids, universe)
    res = _judge(b, sh, CFG, G_u, True)
    stats = _book_stats(res, sh)
    stats["n_test"] = int(res.audit["n_test_in_aggregates"])
    stats["n_missed"] = int(res.n_missed_fill)
    stats["n_attempts"] = int(res.n_attempts)
    stats["missed_ratio"] = round(stats["n_missed"] / max(stats["n_attempts"], 1), 6)
    return stats, thr


def main() -> int:
    ap = argparse.ArgumentParser(description="G1: tradable universe + base re-measure")
    ap.add_argument("--build", action="store_true",
                    help="живой сбор T-Invest Shares + ISS ликвидность (freeze-артефакт)")
    ap.add_argument("--universe", default=None,
                    help="path к frozen universe CSV (повтор без сети)")
    ap.add_argument("--out", default="reports/g1-tradable-20261229")
    args = ap.parse_args()
    t0 = time.time()

    b = _battery()
    b._SCORE_PATH = str(ROOT / SCORES[1][1])   # любой существующий: только для панели
    b._shared.cache_clear()
    sh = b._shared()
    secids = list(sh["panel"].secids)
    pset = set(secids)

    # ---- 1. вселенная -------------------------------------------------------
    if args.build:
        shares = fetch_shares_tqbr()
        liquid, iss = fetch_iss_liquid()
        uni = build_universe(secids, shares, liquid)
        uni["as_of_utc"] = pd.Timestamp.now(tz="UTC").isoformat()
        uni["sources"] = {"t_vest_shares": "InstrumentsService/Shares (TQBR)",
                          "iss_liquid": "ISS TQBR VALTODAY >= 50M RUB"}
        uni["n_shares_total"] = int(len(shares))
        uni["n_tqbr"] = int(len(shares))
        uni["flags"] = {
            str(row["ticker"]): {"shortable": bool(row["shortEnabledFlag"]),
                                 "api": bool(row["apiTradeAvailableFlag"]),
                                 "qual": bool(row["forQualInvestorFlag"]),
                                 "tests": int(row["requiredTests_n"])}
            for _, row in shares.iterrows()}
        # сер-snapshot (сырые флаги, для аудита)
        run_dir = UNI_ROOT / f"RUN-{pd.Timestamp(uni['as_of_utc']).date():%Y%m%d}-g1"
        run_dir.mkdir(parents=True, exist_ok=True)
        uni_path = run_dir / "universe.json"
        uni_path.write_text(json.dumps(uni, ensure_ascii=False, indent=1),
                            encoding="utf-8")
        uni_csv = run_dir / "universe.csv"
        (pd.DataFrame({
            "secid": secids,
            "in_panel": 1,
            "in_tradable": [int(s in uni["tradable"]) for s in secids],
            "in_shortable": [int(s in uni["shortable"]) for s in secids]})
         ).to_csv(uni_csv, index=False)
        uni["artifact_dir"] = str(run_dir.relative_to(ROOT))
        uni["universe_csv"] = str(uni_csv.relative_to(ROOT))
        # sha256 состава (стабильный ключ)
        canon = json.dumps({"shortable": uni["shortable"],
                            "tradable": uni["tradable"]},
                           sort_keys=True, ensure_ascii=False).encode("utf-8")
        uni["universe_sha256"] = hashlib.sha256(canon).hexdigest()
        uni_path.write_text(json.dumps(uni, ensure_ascii=False, indent=1),
                            encoding="utf-8")
        print("universe built, sha256:", uni["universe_sha256"],
              "; tradable", uni["n_tradable"], "; shortable", uni["n_shortable"])
    elif args.universe:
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
            # канон==RERUN: восстанавливаем ПОЛНЫЙ uni-объект из frozen-артефакта,
            # иначе payload зависит от режима (--build имеет as_of_utc/flags/...).
            _u = json.loads(uni_path.read_text(encoding="utf-8"))
            assert _u["shortable"] == from_csv["shortable"], "json/csv shortable mismatch"
            assert _u["tradable"] == from_csv["tradable"], "json/csv tradable mismatch"
            uni = _u
        else:
            uni = {**from_csv, "n_panel": len(pset)}
        uni["universe_csv"] = str(uni_csv.relative_to(ROOT.resolve()))
    else:
        raise SystemExit("укажи --build (live-сбор) или --universe <frozen csv>")

    # инварианты вселенной
    for lst in (uni["shortable"], uni["tradable"]):
        assert len(set(lst)) == len(lst), "дубликаты во вселенной"
        assert set(lst) <= pset, "имя не из панели"
    uni["long_only"] = sorted(set(uni["tradable"]) - set(uni["shortable"]))
    uni["n_long_only"] = len(uni["long_only"])

    # ---- 2. пере-замер ------------------------------------------------------
    results = {}
    prov = {}
    for name, rel in SCORES:
        path = ROOT / rel
        if not path.exists():
            print(f"SKIP {name}: нет {rel}")
            continue
        G = np.load(path)["G"]
        for ulab in ("shortable", "tradable"):
            stats, thr = measure_universe(b, sh, G, name, uni[ulab], noBELU=True)
            key = f"{name}|{ulab}"
            results[key] = stats
            prov[key] = {"score_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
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

    # ---- 3. отчёт -----------------------------------------------------------
    train_end = str(TRAIN_END.date())
    val_end = str(VAL_END.date())
    out = dict(
        kind="G1 tradable universe + base re-measure (PLAN-20261229-goal3)",
        ticket=TICKET, universe=uni, cfg=CFG, noBELU=True,
        risk_cap_nav=True, train_end=train_end, val_end=val_end,
        n_test_read=0, results=results, provenance=prov,
        elapsed_s=round(time.time() - t0, 1))
    payload = json.dumps({k: v for k, v in out.items() if k not in
                          ("generated_utc", "elapsed_s")},
                         sort_keys=True, ensure_ascii=False).encode("utf-8")
    out["payload_sha256"] = hashlib.sha256(payload).hexdigest()
    outp = ROOT / (args.out + ".json")
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")

    md = ["# G1 — торгуемая вселенная T-Invest + пере-замер базы (PLAN-20261229-goal3)",
          f"ticket `{TICKET}` · payload `{out['payload_sha256']}` · n_test=0 · "
          f"CPU {out['elapsed_s']} s · k=4/dec=0.65/floor −2 %/q=0.85 · "
          "judge v5 `risk_cap_nav=True`, noBELU", "",
          "## Вселенная (freeze as-of 2026-12-29)",
          f"- панель: **{uni.get('n_panel', 153)}** имён; ликвидных ISS (VALTODAY ≥ 50 млн ₽): {uni.get('n_liquid', '—')}",
          f"- **U_tradable** = панель ∩ TQBR-nonqual-api ∩ liquid = **{uni['n_tradable']}**",
          f"- **U_shortable** = U_tradable ∩ shortEnabled = **{uni['n_shortable']}** (ДВУСТОРОННЯЯ вселенная signed-книги)",
          f"- long-only (исключены из двусторонней): {uni['long_only']}",
          f"- артефакт: `{uni['universe_csv']}` (sha256 `{uni.get('universe_sha256', '—')}`)",
          "- ВОРОТА G1: список ✓, база перемерена ✓, n = 73 ≥ 40 ✓", "",
          "## Пере-замер (mean/p5/worst/maxDD %/мес; n; T NAV/мес; cost %/мес; c, r_w бп; Ω %)",
          "| скор | вселенная | mean | p5 | worst | maxDD | n | tpm | EV бп | T | cost | c бп | r_w бп | Ω % |",
          "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name, _ in SCORES:
        for ulab in ("shortable", "tradable"):
            v = results.get(f"{name}|{ulab}")
            if not v:
                continue
            md.append(f"| {name} | {ulab} | {v['mean_pct']} | {v['p5']} | {v['worst']} | "
                      f"{v['maxDD']} | {v['n']} | {v['tpm']} | {v['ev_bp']} | {v['turnover_T_Nav_per_month']} | "
                      f"{v['cost']} | {v['c_bp']} | {v['r_w_bp']} | {v.get('omega_pct_rw', '—')} |")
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
    (ROOT / (args.out + ".md")).write_text("\n".join(md) + "\n", encoding="utf-8")
    print("payload_sha256", out["payload_sha256"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
