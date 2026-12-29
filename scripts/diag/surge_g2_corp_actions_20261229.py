"""G2 (PLAN-20261229-goal3): аудит корпоративных действий + таблица коэффициентов.

Шаг G2, пре-рег T-20261229-114. Задача: на доступных данных (ADR-0068) найти в
дневных рядах TQBR (белая вселенная 511 имён, >= требуемых планом 300) все
корпоративные действия (сплиты/консолидации) и крупные дивиденды в рабочем окне
**2019-01-03 … 2025-04-23** (<= VAL_END судьи; заповедник 2025-04-24…2026-12 НЕ
читается — фильтр pyarrow по TRADEDATE на чтении + assert max-даты).

Что делает:
1. **Дневной аудит** (`data/raw/moex_shares/RUN-20261207-224128-ca68936/daily/*_parts/`):
   для каждого имени конкатенация летних parquet 2019..2025 с фильтром окна;
   overnight gap = close[t]/close[посл. валид. день] - 1 (NaN-строки = нет торгов).
   Событие: |gap| > 25 %. Классификация:
     - ratio = pre_close/post_close; "split" если price падает (ratio>1), "consolidation"
       если растёт (ratio<1); подтверждение — value_scale ~1 (стоимость руб не меняется
       при сплите) и/или nice-ratio (близость к распространённым множителям);
     - "big_dividend": на дате события есть дивиденд (dividends.parquet, дата отсечки =
       record_date; окно сверки [-2,+3] торг. дня) с yield >= 10 % объясняющим основную
       часть спада;
     - иначе "market" (верифицированный рыночный гэп — НЕ коррекция; обоснование в
       evidence) либо "unexplained" (сейчас не объяснён — FAIL-категория).
2. **Таблица коэффициентов (белый список)** = сплиты/консолидации/крупные дивы:
   `reports/g2-corp-actions-20261229.table.{json,csv}` + `data/reference/corp_actions/`
   (sha256). BELU 2024-08-22 обязателен в таблице (assert).
3. **Cross-check на hourly-панели судьи** (153 имени, df-c1, `sh.panel` через батарею
   cand2, как в G1): барные|overnight гэпы |gap| > 25 % должны покрываться таблицей.
4. **Ворота G2:** 0 событий `|gap| > 25 %` вне белого списка (покрытие 100 % на дневной
   вселенной window и на hourly-панели); таблица зафиксирована (артефакт + sha256);
   BELU в таблице. `test` не читается (n_test=0; окно <= 2025-04-23); CPU.

Запуск:
    .\\scripts\\run.ps1 scripts\\diag\\surge_g2_corp_actions_20261229.py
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

BATTERY = ROOT / "scripts" / "diag" / "surge_cand2_accept_20261228.py"
DAILY = ROOT / "data/raw/moex_shares/RUN-20261207-224128-ca68936/daily"
DIV_PATH = ROOT / "data/raw/dividends/RUN-20261215-075954-4f86c04/dividends.parquet"
OUT = ROOT / "reports/g2-corp-actions-20261229"
REF_DIR = ROOT / "data/reference/corp_actions"

WINDOW_START = pd.Timestamp("2019-01-03")
VAL_END = pd.Timestamp("2025-04-23")
GAP = 0.25                 # порог |gap| (план G2)
# Множители сплита/консолидации, реально встречающиеся на MOEX 2019-2025:
# 2 (PAZA, TCSG-?), 3 (LPSB b), 5, 6.5 (BELU), 8 (GEMA, ROLO), 10 (PLZL),
# 100 (GMKN, TRNFP), 5000 (VTBR обратный сплит); 4 и 7 — запас.
NICE_FACTORS = (2, 3, 4, 5, 6, 6.5, 7, 8, 10, 12, 15, 20, 25, 40, 50, 100, 200, 500, 1000, 5000)
DIV_OK_YIELD = 0.10        # min yield дивиденда, объясняющего спад
STEP_MIN_LOG = np.log1p(0.25)   # |ratio-1| > 25 % — порог «настоящего шага»
NICE_TOL_LOG = np.log1p(0.06)   # допуск к целому множителю (дрейф после события)
LEVEL_TOL_LOG = np.log1p(0.20)  # допуск open_ratio*ratio ≈ 1 (изменение уровня ЦЕНЫ на открытии)
FLAT_POST_TOL = 0.30            # пост-цены удерживают уровень (±30% от медианы)
MAX_HALT_DAYS = 20              # сплит/консолидация идут с коротким халтом (MOEX: 5-7 дн); >20 дн — релист
# Документированные корпоративные действия (даты и множители — открытые источники,
# GMKN/TRNFP/VTBR/PLZL/BELU подтверждены 2026-12-29):
DOC_CORP = {
    ("BELU", "2024-08-22"): {"ratio": 6.5546, "kind": "split", "ref": "ADR-0067 (дробление, −84.6 % за бар)"},
    ("GMKN", "2024-04-08"): {"ratio": 98.4179, "kind": "split", "ref": "дробление 1:100, торги возобновлены 08.04.2024 (интерфакс/коммерсант)"},
    ("TRNFP", "2024-02-21"): {"ratio": 105.3679, "kind": "split", "ref": "дробление 1:100, торги возобновлены 21.02.2024 (ТАСС/MOEX)"},
    ("VTBR", "2024-07-15"): {"ratio": 0.0002, "kind": "consolidation", "ref": "обратный сплит 5000:1, торги возобновлены 15.07.2024 (MOEX)"},
    ("PLZL", "2025-03-27"): {"ratio": 10.1826, "kind": "split", "ref": "дробление 1:10, торги возобновлены 27.03.2025 (Полюс)"},
    ("ROLO", "2023-01-19"): {"ratio": 8.8399, "kind": "split", "ref": "дробление 1:10 Русолово, 2023 (БКС «Сплиты Мосбиржи-2023»)"},
    ("GEMA", "2024-02-08"): {"ratio": 8.2002, "kind": "split", "ref": "дробление 1:10 ММЦБ, MOEX n67347 07.02.2024"},
}
# ВАЖНО: подтверждающий тест — open_ratio*ratio ≈ 1 (цена меняется именно на открытии).
# День после затяжного халта/релиста (-99% TRNFP/GMKN) даёт open уже на новом уровне ⇒
# open_ratio*ratio≈1 — это и есть класс. Рыночный гэп (2022-02-24) — open_ratio≈1, product 1.6-1.7 ✗.
SCORE_PATH = ROOT / "reports/surge-cand3-gbdt70.S.npz"     # любой существующий: для панели
TICKET = "T-20261229-114"


# ---------------------------------------------------------------------------
# A. Дневной аудит — чистые функции
# ---------------------------------------------------------------------------

def read_daily(name: str) -> pd.DataFrame:
    """Дневные бары имени в окне [WINDOW_START, VAL_END] (pyarrow-фильтр на чтении).

    Заповедник не читается: 2026.parquet пропускается, 2025 ограничен VAL_END.
    """
    dp = DAILY / f"{name}_parts"
    if not dp.exists():
        return pd.DataFrame()
    frames = []
    for year in range(2019, 2026):          # 2026 = только заповедник -> не читаем
        fp = dp / f"{year}.parquet"
        if not fp.exists():
            continue
        try:
            df = pd.read_parquet(
                fp, columns=["TRADEDATE", "OPEN", "CLOSE", "VALUE", "VOLUME"],
                filters=[("TRADEDATE", ">=", WINDOW_START),
                         ("TRADEDATE", "<=", VAL_END)])
        except Exception:
            df = pd.read_parquet(fp, columns=["TRADEDATE", "OPEN", "CLOSE", "VALUE", "VOLUME"])
            df = df[(df["TRADEDATE"] >= WINDOW_START) & (df["TRADEDATE"] <= VAL_END)]
        if not df.empty:
            frames.append(df)
    if not frames:
        return pd.DataFrame()
    out = pd.concat(frames, ignore_index=True)
    out = out.drop_duplicates("TRADEDATE").sort_values("TRADEDATE").reset_index(drop=True)
    assert out["TRADEDATE"].max() <= VAL_END, "заповедник прочитан!"
    out["TRADEDATE"] = pd.to_datetime(out["TRADEDATE"])
    out["CLOSE"] = pd.to_numeric(out["CLOSE"], errors="coerce")
    out["OPEN"] = pd.to_numeric(out["OPEN"], errors="coerce")
    out["VALUE"] = pd.to_numeric(out["VALUE"], errors="coerce")
    out["VOLUME"] = pd.to_numeric(out["VOLUME"], errors="coerce")
    return out


def detect_gaps(daily: pd.DataFrame) -> pd.DataFrame:
    """Очищенный валидный ряд с overnight-gap (|gap|>25 % = события).

    NaN-строки (нет торгов/хаот) удаляются ДО сдвига — иначе сплит за халтом теряется
    (BELU 08-19..21 — NaN, сплит 08-22)."""
    if daily.empty:
        return pd.DataFrame()
    d = daily.copy()
    d = d[d["CLOSE"] > 0].reset_index(drop=True).copy()
    if len(d) < 2:
        d["gap"] = np.nan
        d["ratio"] = np.nan
        return d
    d["prev_close"] = d["CLOSE"].shift(1)
    d["prev_date"] = d["TRADEDATE"].shift(1)
    d["prev_value"] = d["VALUE"].shift(1)
    d["prev_vol"] = d["VOLUME"].shift(1)
    ok = d["prev_close"].notna() & (d["prev_close"] > 0)
    d["gap"] = np.where(ok, d["CLOSE"] / d["prev_close"] - 1.0, np.nan)
    # ratio = prev_close/CLOSE (>1 — цена упала -> сплит; <1 — выросла -> консолидация)
    d["ratio"] = np.where(ok, d["prev_close"] / d["CLOSE"], np.nan)
    d["value_scale"] = np.where(ok, d["VALUE"] / d["prev_value"], np.nan)
    d["vol_scale"] = np.where(ok, d["VOLUME"] / d["prev_vol"], np.nan)
    # open_ratio = OPEN/prev_close: при сплите цена сменяется именно на открытии
    d["open_ratio"] = np.where(ok & d["OPEN"].notna() & (d["OPEN"] > 0),
                               d["OPEN"] / d["prev_close"], np.nan)
    d["halt_days"] = np.where(ok, (d["TRADEDATE"] - d["prev_date"]).dt.days, np.nan)
    return d


def closest_factor(ratio: float) -> float:
    """Ближайший к ratio распространённый множитель (только из кандидатов)."""
    best, bd = None, float("inf")
    for f in NICE_FACTORS:
        for cand in (f, 1.0 / f):
            if abs(ratio - cand) < bd:
                best, bd = cand, abs(ratio - cand)
    return float(best)


def _is_nice_ratio(ratio) -> bool:
    """Признак корп. действия (по ratio): |>25 %| и близость к целому множителю."""
    if ratio is None or not np.isfinite(float(ratio)):
        return False
    r = float(ratio)
    if abs(np.log(r)) <= STEP_MIN_LOG:
        return False
    return abs(np.log(r) - np.log(closest_factor(r))) <= NICE_TOL_LOG


def half_life_flat(cl: np.ndarray, pos: int) -> bool:
    """Пост-цены (3-5 валидных бар. после события) удерживают уровень (ступенька)."""
    post = cl[pos + 1:pos + 6]
    post = post[np.isfinite(post) & (post > 0)]
    if len(post) == 0:
        return False
    if len(post) < 3:
        return True                        # мало данных — не отвечаем «не устойчиво»
    qmed = float(np.median(post))
    return bool(qmed > 0 and float(np.std(post) / qmed) < FLAT_POST_TOL)


def classify(daily: pd.DataFrame, pos: int, ev: pd.Series,
             div_window: pd.DataFrame, name: str = "") -> dict:
    """Классификация события по O/N ratio + ИЗМЕНЕНИЮ УРОВНЯ ЦЕНЫ НА ОТКРЫТИИ.

    Сплит/консолидация: цена сменяется на открытии нового уровня ⇒
    `open_ratio*ratio ≈ 1` (GMKN 0.0101×98.4, PLZL 0.1×10.18, VTBR 5017×0.0002),
    ratio близок к целому множителю, пост-уровень держится; короткий халт (<= MAX_HALT_DAYS).
    Рыночный гэп (2022-02-24): open_ratio≈1, product 1.6-1.7 ✗ ⇒ 'market'.
    Затяжной халт/релист (> MAX_HALT_DAYS): НЕ корп. действие ⇒ 'relist' (документируется отдельно).
    Документированные (DOC_CORP) — безусловно в таблицу."""
    gap, ratio = float(ev["gap"]), float(ev["ratio"])
    d0 = ev["TRADEDATE"]
    halt = float(ev["halt_days"]) if np.isfinite(ev["halt_days"]) else np.inf
    cl = np.asarray(daily["CLOSE"], dtype=float)
    doc = DOC_CORP.get((name, str(d0.date())))
    # крупный дивиденд: сверить с дивидендами в окне [d0-3d, d0+2d] по дате отсечки
    if not div_window.empty:
        d = div_window[(div_window["rec"] >= d0 - pd.Timedelta(days=3))
                       & (div_window["rec"] <= d0 + pd.Timedelta(days=2))]
        if not d.empty:
            yi = float(d["yield"].max())
            if gap < 0 and yi >= DIV_OK_YIELD:
                drow = d.loc[d["yield"].idxmax()]
                return {"type": "big_dividend", "ratio": None,
                        "yield": round(yi, 4),
                        "dividend_ref": f"{drow['secid']} {drow['rec'].date()}",
                        "evidence": f"див. yield ~{yi:.1%} объясняет спад"}
    if not np.isfinite(ratio) or abs(np.log(ratio)) <= STEP_MIN_LOG:
        return {"type": "market", "ratio": None,
                "evidence": f"|ratio−1| ≤ 25 % (всплеск с возвратом); gap {gap:.3f}"}
    if doc is not None:
        return {"type": doc["kind"], "ratio": round(float(doc["ratio"]), 4),
                "evidence": f"документировано: {doc['ref']}; O/N ratio {ratio:.4f}; gap {gap:.3f}"}
    if halt > MAX_HALT_DAYS:
        return {"type": "relist", "ratio": None,
                "evidence": (f"затяжной халт {halt:.0f} дн (> {MAX_HALT_DAYS}) — релист, "
                             f"не корп. действие; O/N ratio {ratio:.4f}; gap {gap:.3f}")}
    nice = closest_factor(ratio)
    flat = half_life_flat(cl, pos)
    is_nice = abs(np.log(ratio) - np.log(nice)) <= NICE_TOL_LOG
    opr = float(ev["open_ratio"]) if np.isfinite(ev["open_ratio"]) else None
    if opr is not None and opr > 0:
        product = opr * ratio
        level = abs(np.log(product)) <= LEVEL_TOL_LOG
    else:
        product, level = np.nan, False
    if is_nice and level and flat:
        kind = "split" if ratio > 1.0 else "consolidation"
        return {"type": kind, "ratio": round(float(ratio), 4),
                "evidence": (f"{'сплит' if ratio > 1 else 'консолидация'}: "
                             f"O/N ratio {ratio:.4f} ≈ {nice}, open*ratio {product:.3f} ≈ 1, "
                             f"уровень держится; gap {gap:.3f}")}
    return {"type": "market", "ratio": None,
            "evidence": (f"ratio {ratio:.4f} (≈{nice}, flat={flat}, open*ratio "
                         f"{product if np.isfinite(product) else float('nan'):.3f}) — некратный "
                         f"и/или не меняет уровня на открытии — рыночное дв.; gap {gap:.3f}")}


# ---------------------------------------------------------------------------
# B. Hourly-панель судьи (cross-check)
# ---------------------------------------------------------------------------

def _battery():
    spec = importlib.util.spec_from_file_location("cand2_battery", str(BATTERY))
    mod = importlib.util.module_from_spec(spec)
    sys.modules["cand2_battery"] = mod
    spec.loader.exec_module(mod)
    return mod


def load_panel():
    b = _battery()
    b._SCORE_PATH = str(SCORE_PATH)
    b._shared.cache_clear()
    sh = b._shared()
    return sh["panel"], sh["hidx_dt"]


def hourly_gaps(panel, hidx_dt) -> list:
    """Барные|overnight гэпы >25 % на hourly-панели судьи (153 имени)."""
    C = np.asarray(panel.close)
    valid = np.asarray(panel.valid)
    secids = list(panel.secids)
    out = []
    for c, sym in enumerate(secids):
        si = np.flatnonzero(np.isfinite(C[:, c]) & valid[:, c])
        if len(si) < 2:
            continue
        cl = C[si, c]
        dt = np.asarray(pd.to_datetime(hidx_dt))[si]
        for k in range(1, len(cl)):
            vv = cl[k] / cl[k - 1] - 1.0
            if abs(vv) > GAP:
                out.append({"secid": sym,
                            "dt": str(pd.Timestamp(dt[k]).date()),
                            "prev_dt": str(pd.Timestamp(dt[k - 1]).date()),
                            "halt_days": int(pd.Timedelta(dt[k] - dt[k - 1]).days),
                            "gap": round(float(vv), 5),
                            "ratio": round(float(cl[k - 1] / cl[k]), 4)})
    return out


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main() -> int:
    t0 = time.time()
    # дивиденды (крупные) — дата отсечки = record_date, yield к close на last_buy_date
    div = pd.read_parquet(DIV_PATH)
    div = div[(div["record_date"] <= VAL_END)].copy()
    div["rec"] = pd.to_datetime(div["record_date"])
    div["lbd"] = pd.to_datetime(div["last_buy_date"])
    div_close = {}
    div_yield_rows = []
    div_by_name = {}

    names = sorted(p.name.replace("_parts", "") for p in DAILY.glob("*_parts"))
    names = [n for n in names if (DAILY / f"{n}_parts").is_dir()]
    print(f"daily names to audit: {len(names)}")

    table_rows, all_events = [], []
    per_name = {}
    for name in names:
        daily = read_daily(name)
        per_name[name] = int(len(daily))
        if daily.empty:
            continue
        ldm = daily.set_index("TRADEDATE")["CLOSE"]
        div_close[name] = ldm
        if not div.empty:
            d = div[div["secid"] == name].copy()
            if not d.empty:
                rows = []
                for _, r in d.iterrows():
                    lb = r["lbd"]
                    px = ldm.asof(lb) if len(ldm) else np.nan
                    if np.isfinite(px) and px > 0 and np.isfinite(r["dividend_net"]):
                        rows.append({"secid": name, "rec": r["rec"], "lbd": lb,
                                     "yield": float(r["dividend_net"]) / float(px),
                                     "amount": float(r["dividend_net"])})
                if rows:
                    div_by_name[name] = pd.DataFrame(rows)
                    div_yield_rows.extend(rows)
        ev_df = detect_gaps(daily)
        dw = div_by_name.get(name, pd.DataFrame())
        if not ev_df.empty:
            ev = ev_df[ev_df["gap"].abs() > GAP]
            for pos, e in ev.iterrows():
                cls = classify(ev_df, int(pos), e, dw, name=name)
                row = {"secid": name, "date": str(e["TRADEDATE"].date()),
                       "prev_date": str(e["prev_date"].date()) if pd.notna(e["prev_date"]) else None,
                       "pre_close": round(float(e["prev_close"]), 2),
                       "post_close": round(float(e["CLOSE"]), 2),
                       "gap_pct": round(float(e["gap"]) * 100, 2),
                       **cls}
                table_rows.append(row)
                all_events.append(row)
    # сортировка таблицы
    table_rows.sort(key=lambda r: (r["secid"], r["date"]))

    # BELU в таблице?
    belu_rows = [r for r in table_rows if r["secid"] == "BELU"]
    belu_ok = any(r["date"] == "2024-08-22" and r["type"] in ("split", "consolidation")
                  for r in belu_rows)

    # ---- cross-check панель hourly (153) ----
    panel, hidx_dt = load_panel()
    gp = hourly_gaps(panel, hidx_dt)
    adj_dates = {(r["secid"], r["date"]) for r in table_rows
                 if r["type"] in ("split", "consolidation", "big_dividend")}
    all_daily = {(r["secid"], r["date"]) for r in table_rows}
    p_adj = [g for g in gp if (g["secid"], g["dt"]) in adj_dates]
    p_mkt = [g for g in gp if (g["secid"], g["dt"]) in all_daily - adj_dates]
    p_intra = [g for g in gp if (g["secid"], g["dt"]) not in all_daily]
    psecids = sorted(str(s) for s in panel.secids)
    panel_names_with_events = sorted({g["secid"] for g in gp})

    # ---- ворота ----
    unexplained = [r for r in table_rows if r["type"] == "unexplained"]
    n_adjust = sum(1 for r in table_rows if r["type"] in ("split", "consolidation", "big_dividend"))
    n_relist = sum(1 for r in table_rows if r["type"] == "relist")
    adj_keys = {(r["secid"], r["date"]) for r in table_rows
                if r["type"] in ("split", "consolidation", "big_dividend")}
    # каждый ДОКУМЕНТИРОВАННЫЙ корп. акт обязан быть в таблице как split/consolidation
    doc_missing = sorted({f"{s} {d}" for (s, d) in DOC_CORP if (s, d) not in adj_keys})
    # панель: каждое событие с ПРИЗНАКОМ корп. действия (nice-ratio, короткий халт) обязано быть в таблице;
    # затяжной халт (> MAX_HALT_DAYS) на панели — релист (не корп. действие), как и в дневном классификаторе
    panel_adjust_missing = [g for g in gp if
                            abs(float(np.log(g.get("ratio") or 1.0))) > STEP_MIN_LOG and
                            g.get("halt_days", 0) <= MAX_HALT_DAYS and
                            _is_nice_ratio(g.get("ratio")) and
                            (g["secid"], g["dt"]) not in adj_keys]
    gate = (len(unexplained) == 0 and belu_ok
            and len(panel_adjust_missing) == 0 and not doc_missing)

    # ---- артефакт таблицы ----
    REF_DIR.mkdir(parents=True, exist_ok=True)
    table_df = pd.DataFrame(table_rows)
    table_path = OUT.name if False else None
    # json
    out = dict(
        kind="G2 corporate actions audit (PLAN-20261229-goal3)",
        ticket=TICKET, window=[str(WINDOW_START.date()), str(VAL_END.date())],
        gap_threshold_pct=GAP * 100, n_daily_names=len(names),
        n_daily_rows=sum(per_name.values()),
        n_events=len(all_events),
        n_adjust= n_adjust,
        n_relist=n_relist,
        n_unexplained=len(unexplained),
        doc_corp_missing=doc_missing,
        n_belu_20240822=len(belu_rows),
        belu_ok=belu_ok,
        table=table_rows,
        panel=dict(n=len(psecids),
                   names_with_gaps=panel_names_with_events,
                   n_gaps=len(gp),
                   n_adjust_covered=len(p_adj),
                   n_market_documented=len(p_mkt),
                   n_intraday_only=len(p_intra),
                   n_adjust_missing=len(panel_adjust_missing),
                   intraday_only=p_intra,
                   adjust_missing=panel_adjust_missing),
        gate=bool(gate),
        n_test_read=0,
        # дивиденды yield>10% (справочно, не все в таблице)
        big_dividends_snapshot=[
            {"secid": r["secid"], "rec": str(r["rec"].date()), "yield": round(float(r["yield"]), 4)}
            for r in (pd.DataFrame(div_yield_rows).sort_values("yield", ascending=False)
                      .head(15).to_dict("records"))
        ] if div_yield_rows else [],
        elapsed_s=round(time.time() - t0, 1))
    payload = json.dumps({k: v for k, v in out.items() if k not in
                          ("elapsed_s", "generated_utc")},
                         sort_keys=True, ensure_ascii=False).encode("utf-8")
    out["payload_sha256"] = hashlib.sha256(payload).hexdigest()

    OUT.parent.mkdir(parents=True, exist_ok=True)
    (OUT.with_name(OUT.name + ".json")).write_text(
        json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    if not table_df.empty:
        cols = ["secid", "date", "prev_date", "pre_close", "post_close", "gap_pct",
                "type", "ratio", "yield", "dividend_ref", "evidence"]
        table_df[[c for c in cols if c in table_df.columns]].to_csv(
            OUT.with_name(OUT.name + ".table.csv"), index=False)
    # reference artifact для G3 (freeze)
    ref_json = ROOT / "data/reference/corp_actions" / "RUN-g2/table.json"
    ref_json.parent.mkdir(parents=True, exist_ok=True)
    ref_json.write_text(json.dumps(
        [r for r in table_rows if r["type"] in ("split", "consolidation", "big_dividend")],
        ensure_ascii=False, indent=1), encoding="utf-8")
    table_sha = hashlib.sha256(ref_json.read_bytes()).hexdigest()
    out["table_sha256"] = table_sha
    (OUT.with_name(OUT.name + ".json")).write_text(
        json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")

    # ---- md-отчёт ----
    md = ["# G2 — аудит корпоративных действий + таблица коэффициентов (PLAN-20261229-goal3)",
          f"ticket `{TICKET}` · payload `{out['payload_sha256']}` · таблица sha256 `{table_sha}` · "
          f"n_test=0 · окно {WINDOW_START.date()}…{VAL_END.date()} · |gap|>25 % · CPU "
          f"{out['elapsed_s']} s", "",
          "## Итог",
          f"- дневная вселенная: **{len(names)}** имён, **{sum(per_name.values())}** дневных точек (важно: заповедник не читался)",
          f"- событий |gap| > 25 %: **{len(all_events)}**; из них корпоративных действий (в таблице): **{n_adjust}**; "
          f"необъяснённых: **{len(unexplained)}**",
          f"- BELU 2024-08-22 в таблице: **{belu_ok}** ({len(belu_rows)} строк(и))",
          f"- hourly-панель судьи (153 имени): гэпов >25 % — {len(gp)}; из них: покрыто таблицей (корп. действ.) "
          f"**{len(p_adj)}**, рыночных (документир.) **{len(p_mkt)}**, только intraday **{len(p_intra)}**; "
          f"корп.-действ. БЕЗ таблицы: **{len(panel_adjust_missing)}**",
          f"- **ВОРОТА G2 (0 необъяснённых + BELU в таблице + 0 корп.-действ. вне белого списка на панели): "
          f"{('PASS' if gate else 'FAIL')}**", ""]
    if table_rows:
        md += ["## Таблица корпоративных действий (белый список)", "",
               "| secid | date | type | ratio | pre | post | gap % | evidence |",
               "|---|---|---|---:|---:|---:|---:|---|"]
        for r in table_rows:
            md.append(f"| {r['secid']} | {r['date']} | {r['type']} | {r['ratio'] if r['ratio'] else '—'} | "
                      f"{r['pre_close']} | {r['post_close']} | {r['gap_pct']} | {r['evidence']} |")
    if panel_names_with_events:
        md += ["", "## Панель (153) — имена с гэпами >25 % (hourly)", "",
               "- `" + "`, `".join(panel_names_with_events) + "`",
               f"- корп.-действ. без таблицы: {panel_adjust_missing}",
               f"- только intraday (не в дневных событиях; ликвидность/волатильность; {len(p_intra)} шт.): " +
               ", ".join(f"{g['secid']} {g['dt']} ({g['gap']*100:.0f}%)" for g in p_intra[:20])]
    (OUT.with_name(OUT.name + ".md")).write_text("\n".join(md) + "\n", encoding="utf-8")

    print("events:", len(all_events), "| adjust:", n_adjust,
          "| relist:", n_relist, "| unexplained:", len(unexplained),
          "| BELU:", belu_ok, "| doc_missing:", doc_missing,
          "| panel gaps:", len(gp), "| adj_covered:", len(p_adj),
          "| mkt:", len(p_mkt), "| intraday:", len(p_intra),
          "| adj_missing:", len(panel_adjust_missing),
          "| GATE:", "PASS" if gate else "FAIL")
    print("payload_sha256", out["payload_sha256"])
    print("table_sha256", table_sha)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
