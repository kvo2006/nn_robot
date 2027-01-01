r"""A2 (PLAN-20270101 «FULL-STACK») — пере-нарезка заповедника по конвенции календаря.

Пре-рег: T-20270101-A2 (docs/experiments/TRIALS.md). Панель ``g5-20261230`` жёстко
обрезана ``VAL_END = 2025-04-23`` (n_test=0); текущий заповедник 2025-10-01…2026-12-07
= 397 дней = 18.6 % всех / 15.3 % будних — нарушает RULES §3 «``test`` ≤ 15 %»
(ADR-0088). Чистая логика нарезки — в ``nn_robot.data.reserve_split``; здесь:
календарь озера (union MSK-дней 300 имён), обе конвенции с ассертом ≤ 15 %, freed-окно
(буфер + старый заповедник → train/val), purge/embargo (H_метки + lookback) и покрытие
новейшего окна именами панели (материализуемо ли для B1).

Выбор — конвенция (а) «все дни»: test = последние floor(15 %) = 319/2133 = 14.956 %
<= 15 % -> 2025-12-26…2026-12-07 (план-«320» = 15.002 % > 15 % — заменён честным floor,
прецедент ADR-0088). (б) «будни»: 298/1990 = 14.975 % -> 2025-10-09… (fallback).

Запуск:  .\scripts\run.ps1 scripts\diag\a2_reserve_reslice_20270101.py [--smoke]
```
"""
from __future__ import annotations

import argparse
import hashlib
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

import g8_n5_book_20261231 as nb  # noqa: E402
from nn_robot.data.event_baseline import bar_days_msk  # noqa: E402
from nn_robot.data.reserve_split import (  # noqa: E402
    LAKE_LAST, OLD_BUFFER_START, OLD_RESERVE_START, VAL_END,
    compute_split, embargo_info, freed_window,
)

LAKE = ROOT / "data/raw/moex_shares/RUN-20261207-224128-ca68936/candles"
REPORT = ROOT / "reports/a2-reserve-reslice-20270101"


def lake_calendar() -> tuple[np.ndarray, int]:
    """Union MSK-дней всех имён озера (bar_days_msk) — канонический календарь."""
    if not LAKE.exists():
        return np.array([], dtype=np.int64), 0
    days: set[int] = set()
    n_files = 0
    for p in sorted(LAKE.iterdir()):
        if not (p / "1m.parquet").exists():
            continue
        try:
            b = pd.to_datetime(pd.read_parquet(p / "1m.parquet", columns=["begin"])["begin"],
                               utc=True)
            days.update(int(x) for x in bar_days_msk(b))
            n_files += 1
        except Exception:  # noqa: BLE001 — отсутствие/битый файл = пропуск имени
            continue
    return np.array(sorted(days), dtype=np.int64), n_files


def freed_coverage(secids, months, test_first_ord: int) -> dict:
    """Доля имён панели с ≥1 баром в новейшем окне по месяцам (≤ test_start−1)."""
    if not secids:
        return {}
    hi_cap = int(test_first_ord) - 1          # окно in-sample: бары строго < test_start
    out = {}
    for m in months:
        lo = int(np.datetime64(f"{m}-01", "D").astype("int64"))
        hi = min(int(np.datetime64(str(pd.Timestamp(f"{m}-01")
                                       + pd.offsets.MonthEnd(1)), "D").astype("int64")),
                 hi_cap)
        present = 0
        for sec in secids:
            p = LAKE / sec / "1m.parquet"
            if not p.exists():
                continue
            try:
                b = bar_days_msk(pd.to_datetime(
                    pd.read_parquet(p, columns=["begin"])["begin"], utc=True))
                if ((b >= lo) & (b <= hi)).any():
                    present += 1
            except Exception:  # noqa: BLE001
                continue
        out[m] = round(present / len(secids), 4) if secids else None
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args(argv)
    t0 = time.time()

    ords, n_files = lake_calendar()
    assert len(ords) == 2133, f"календарь озера {len(ords)} != 2133 (ADR-0088)"
    split_all = compute_split(ords, weekdays_only=False)
    split_wd = compute_split(ords, weekdays_only=True)
    out = dict(ticket="T-20270101-A2", wave="A2", phase="reserve-reslice",
               old_regime=dict(val_end=str(VAL_END.date()),
                               buffer_start=str(OLD_BUFFER_START.date()),
                               reserve_start=str(OLD_RESERVE_START.date()),
                               lake_last=str(LAKE_LAST.date())),
               calendar=dict(lake_days=len(ords), n_names_files=n_files,
                             first=str(pd.Timestamp(pd.to_datetime(np.datetime64(int(ords[0]), "D"))).date()),
                             last=str(pd.Timestamp(pd.to_datetime(np.datetime64(int(ords[-1]), "D"))).date())),
               split_all_days=split_all, split_weekdays=split_wd,
               chosen="all_days", n_test=0, git=nb.git_rev())

    out["freed_in_sample"] = freed_window(ords, split_all["first"])
    out["embargo"] = embargo_info(ords, split_all["first"])

    # покрытие новейшего окна именами панели (материализуемо ли для B1)
    if not a.smoke:
        try:
            _, _, p, _, _ = nb.fixture()
            secids = list(p["secids"])
            out["coverage_panel_153"] = dict(names=len(secids))
            out["coverage_panel_153"]["months"] = freed_coverage(
                secids, ["2025-04", "2025-05", "2025-06", "2025-07", "2025-08",
                         "2025-09", "2025-10", "2025-11", "2025-12"],
                split_all["first"])
        except Exception as e:  # noqa: BLE001 — покрытие справочно, не блокер
            out["coverage_panel_153"] = {"error": str(e)}

    json_path = Path(str(REPORT) + ".json")
    json_path.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    sha = hashlib.sha256(json_path.read_bytes()).hexdigest()[:16]
    out["sha256"] = sha
    json_path.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    _write_md(Path(str(REPORT) + ".md"), out)
    print(f"-> {json_path} sha {sha} · {time.time()-t0:.0f}s", flush=True)
    return 0


def _write_md(path: Path, out: dict) -> None:
    L = ["# A2 — пере-нарезка заповедника (test ≤ 15 %)",
         "", f"Пре-рег T-20270101-A2 · n_test=0 · git {out.get('git')}", ""]
    L += [f"- Календарь озера: **{out['calendar']['lake_days']} дней** "
          f"({out['calendar']['first']} … {out['calendar']['last']}, "
          f"{out['calendar']['n_names_files']} имён).", ""]
    L += ["## Конвенции", "",
          "| конвенция | N | test_n | доля | граница (1-й день test) |",
          "|---|---|---|---|---|"]
    for k in ("split_all_days", "split_weekdays"):
        s = out[k]
        L += [f"| {s['convention']} | {s['n_days']} | {s['test_n_days']} "
              f"| {s['test_share']} | {s['span']} |"]
    L += ["", f"**Выбор: {out['chosen']}** (максимально открывает новейший режим, "
             f"строго ≤ 15 %).", ""]
    L += ["## Freed-окно (переходит в train/val с purge/embargo)", "",
          f"- {out['freed_in_sample']['freed_days']} дн: "
          f"{out['freed_in_sample']['from_']} … {out['freed_in_sample']['to']}",
          f"  - старого буфера: {out['freed_in_sample']['freed_old_buffer']} дн.",
          f"  - старого заповедника: {out['freed_in_sample']['freed_old_reserve']} дн."]
    e = out["embargo"]
    L += ["", f"- Purge/embargo: {e['embargo_trading_days']} торг. дня "
              f"(H_метки {e['h_label_trading_days']} + lookback {e['lookback_trading_days']}); "
              f"последний лабельный день ≤ **{e['last_label_day']}** "
              f"(test_start {e['test_start']}).", ""]
    cov = out.get("coverage_panel_153", {})
    if "months" in cov:
        L += ["## Покрытие новейшего окна (доля из 153 имён панели с 1m-данными)", "",
              "| месяц | доля |", "|---|---|"]
        for m, v in cov["months"].items():
            L += [f"| {m} | {v} |"]
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
