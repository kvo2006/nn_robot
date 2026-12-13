"""Инвентарь кандидатных «принудительных потоков»: сколько событий/мес даёт каждый источник в проекте.

Назначение: числа для PLAN-20261213j §«широта» — не гипотеза, а инвентаризация уже лежащих данных.
Только train/val (по календарю панели); test не агрегируется.
Выход: reports/plan-family-supply-20261213.json
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
PANEL = ROOT / "data/reference/xsec_panel/RUN-20261208-xsec1/panel.parquet"
DIV = ROOT / "data/raw/dividends/RUN-20261209-153338-86195cf/dividends.parquet"
IMOEX = ROOT / "data/raw/imoex/RUN-20261208-imoex-full/imoex_daily.parquet"
OUT = ROOT / "reports" / "plan-family-supply-20261213.json"


def main() -> None:
    out: dict[str, object] = {}
    panel = pd.read_parquet(PANEL, columns=["secid", "day", "segment", "close", "value"])
    panel["day"] = pd.to_datetime(panel["day"])
    tr = panel[panel["segment"].isin(["train", "val"])]
    months_tr = tr["day"].dt.to_period("M").nunique()
    out["panel"] = {
        "rows_all": int(len(panel)),
        "rows_trainval": int(len(tr)),
        "n_secid_all": int(panel["secid"].nunique()),
        "n_secid_trainval": int(tr["secid"].nunique()),
        "n_days_trainval": int(tr["day"].nunique()),
        "months_trainval": int(months_tr),
        "day_min": str(tr["day"].min().date()),
        "day_max": str(tr["day"].max().date()),
    }
    # семья M1b: дивидендные ОБЪЯВЛЕНИЯ (declared_date), а не отсечки
    div = pd.read_parquet(DIV)
    d = div.copy()
    for c in ("declared_date", "last_buy_date", "record_date"):
        if c in d.columns:
            d[c] = pd.to_datetime(d[c], errors="coerce")
    seg_by_day = panel.groupby("day")["segment"].first()
    seg_by_day.index = pd.to_datetime(seg_by_day.index)
    families: dict[str, object] = {}
    for col, label in (("declared_date", "M1b_dividend_announcement"), ("last_buy_date", "M1a_last_buy"), ("record_date", "M1c_record_date")):
        if col not in d.columns:
            continue
        e = d.dropna(subset=[col]).copy()
        e["seg"] = e[col].map(seg_by_day)
        e = e[e["seg"].isin(["train", "val"])]
        e["month"] = pd.to_datetime(e[col]).dt.to_period("M").astype(str)
        families[label] = {
            "n_events": int(len(e)),
            "n_secid": int(e["secid"].nunique()),
            "events_per_month": round(len(e) / max(e["month"].nunique(), 1), 2),
            "n_months": int(e["month"].nunique()),
        }
    out["dividend_families"] = families
    # IMOEX: даты ребалансировки (3-я пятница март/июнь/сент/декабрь) как календарные события
    if IMOEX.exists():
        ix = pd.read_parquet(IMOEX)
        out["imoex"] = {"rows": int(len(ix)), "columns": list(ix.columns)[:20]}
    # опционные экспирации как событие для базового актива
    opt_root = ROOT / "data/raw/options_history"
    files = list(opt_root.rglob("*.parquet"))
    out["options_history"] = {"n_parquet": len(files)}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
