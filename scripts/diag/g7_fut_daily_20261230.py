# -*- coding: utf-8 -*-
"""G7: детерминированный дневной фьючерс-артефакт для шага N3 (кросс-актив)
SIGNAL-RESET (PLAN-20261230). CPU-only, без RNG, без git-записи, без сети.

Вход:
- фьючерсы 1m: data/raw/moex_iss/candles/RUN-20261128-211210-3fe426b/<SR*|GZ*|IMOEXF>/1m.parquet
- спот SBER/GAZP: канон-панель provider() из scripts/diag/g5_judge_20261230.py (.close raw)
- спот IMOEX: data/raw/imoex/RUN-20261208-imoex-full/imoex_daily.parquet (TRADEDATE/CLOSE)

Правила (PIT, ADR-0044: test не читается, day <= 2025-04-23, n_test=0):
1. Активный контракт на T: среди контрактов с >=1 баром на T минимальный
   «оценённый срок экспирации» (последняя дата в его 1m-файле); tie -> код лекс-меньше.
2. fwd_close(T) — close последнего 1m-бара активного контракта на T (MSK wall).
3. fwd_ret(prev->T): если активные контракты различаются -> NaN (нет ложных спредов).
4. roll_1d/roll_5d — как в ТЗ; prev — предыдущий день с данными этого asset.
5. Будущих значений нет; детерминизм (sorted, без RNG).

Выход: daily.parquet + manifest.json (этот же каталог) и reports/g7-fut-daily-20261230.{json,md}.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[4]          # D:/Projects/nn_robot
FUT = ROOT / "data/raw/moex_iss/candles/RUN-20261128-211210-3fe426b"
IMOEX_SPOT = ROOT / "data/raw/imoex/RUN-20261208-imoex-full/imoex_daily.parquet"
OUT_DIR = ROOT / "data/processed/datasets/g7-fut-daily-20261230"
REPORT = ROOT / "reports/g7-fut-daily-20261230"
CUT_DAY = pd.Timestamp("2025-04-23")
G5_JUDGE = ROOT / "scripts/diag/g5_judge_20261230.py"
ASSETS = ("SBER", "GAZP", "IMOX")
PREFIXES = {"SBER": "SR", "GAZP": "GZ", "IMOX": "IMOEXF"}
MSK = pd.Timedelta(hours=3)

for _p in (str(ROOT), str(ROOT / "scripts"), str(ROOT / "scripts/diag"), str(ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None, f"spec {path}"
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def git_rev() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(ROOT),
                                       stderr=subprocess.DEVNULL).decode().strip()
    except Exception:                                # noqa: BLE001
        return "unknown"


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


# --------------------------------------------------------------------------
# 1) спот-серии (панель provider -> SBER/GAZP; imoex_daily -> IMOX)
# --------------------------------------------------------------------------

def load_spot() -> tuple[dict, dict]:
    """Возвращает ({asset: Series(spot_close по date)}, {asset: spot_note})."""
    g5 = load_module(G5_JUDGE, "g5_judge_g7")
    p = g5.provider()
    panel = p["panel"]                               # raw панель, .close (20087,153)
    secids = [str(s) for s in panel.secids]
    slot_day = np.asarray([pd.Timestamp(d) for d in panel.slot_day])
    slot_hour = np.asarray(panel.slot_hour, dtype=np.int64)
    close = np.asarray(panel.close, dtype=np.float64)

    def col_of(name: str) -> int:
        hits = [i for i, s in enumerate(secids) if s.upper() == name.upper()]
        assert len(hits) == 1, f"secid {name} в панели: {hits} из {len(secids)}"
        return hits[0]

    # по-именной spot_close: последний (по slot_hour) валидный слот дня
    day_order = np.argsort(slot_day, kind="stable")
    spot: dict[str, pd.Series] = {}
    notes: dict[str, dict] = {}
    for name in ("SBER", "GAZP"):
        c = col_of(name)
        rec: dict[pd.Timestamp, float] = {}
        per_day: dict[pd.Timestamp, list[tuple[int, float]]] = {}
        for i in day_order:
            d = slot_day[i]
            h = slot_hour[i]
            v = close[i, c]
            if np.isfinite(v):
                per_day.setdefault(d, []).append((h, float(v)))
        for d, items in per_day.items():
            items_sorted = sorted(items, key=lambda t: -t[0])   # убывание по часу
            rec[d] = items_sorted[0][1]                          # последний слот дня
        s = pd.Series(rec).sort_index()
        s.index = pd.to_datetime(s.index)
        spot[name] = s
        notes[name] = {"panel_secid": secids[c], "n_days_spot": int(len(s)),
                       "first": str(s.index.min().date()), "last": str(s.index.max().date())}
    # IMOX: imoex_daily
    im = pd.read_parquet(IMOEX_SPOT)
    im = im.copy()
    im["day"] = pd.to_datetime(im["TRADEDATE"]).dt.normalize()
    s = pd.Series(im["CLOSE"].to_numpy(dtype=float), index=im["day"].to_numpy())
    s = s[~s.index.duplicated(keep="first")].sort_index()
    spot["IMOX"] = s
    notes["IMOX"] = {"panel_secid": None, "n_days_spot": int(len(s)),
                     "first": str(s.index.min().date()), "last": str(s.index.max().date())}
    return spot, notes


# --------------------------------------------------------------------------
# 2) фьючерсы: дневные агрегаты по контрактам + оценка экспирации
# --------------------------------------------------------------------------

def contract_daily(path: Path, code: str):
    df = pd.read_parquet(path)
    df = df[["begin", "close"]]
    msk = df["begin"] + MSK
    day = msk.dt.normalize().dt.date.astype("datetime64[ns]")
    df["day"] = day
    df = df.sort_values("begin", kind="stable")      # детерминированно
    # оценка экспирации = последняя дата в файле (публичный календарь)
    expiry = pd.Timestamp(df["day"].max()).normalize()
    d = df[df["day"] <= CUT_DAY].copy()              # режем строго (test не читается)
    if d.empty:
        g = d
    else:
        g = d.groupby("day", sort=True)["close"].agg(["last", "count"])
        g = g.rename(columns={"last": "fwd_close", "count": "n_bars"})
    return g, expiry


def build_futures() -> tuple[dict, dict]:
    """{asset: DataFrame(day, active_contract, fwd_close, n_bars)} + notes."""
    per_asset: dict[str, pd.DataFrame] = {}
    notes: dict[str, dict] = {}
    for asset, pref in PREFIXES.items():
        codes = sorted([c.name for c in (FUT / "").iterdir()
                        if c.is_dir() and c.name.startswith(pref)])
        daily: dict[str, pd.DataFrame] = {}
        expiry: dict[str, pd.Timestamp] = {}
        code_first: dict[str, pd.Timestamp] = {}
        code_last_cut: dict[str, pd.Timestamp] = {}
        code_ndays: dict[str, int] = {}
        for code in codes:
            g, exp = contract_daily(FUT / code / "1m.parquet", code)
            if g is not None and len(g):
                daily[code] = g
                expiry[code] = exp
                code_first[code] = pd.Timestamp(g.index.min())
                code_last_cut[code] = pd.Timestamp(g.index.max())
                code_ndays[code] = int(len(g))
        all_days = sorted({d for g in daily.values() for d in g.index.unique()})
        recs = []
        active_by_day = {}
        for d in all_days:
            cands = [c for c in daily if d in daily[c].index]
            key = min((expiry[c], c) for c in cands)  # min(exiry, code) -> активный
            active = key[1]
            active_by_day[d] = active
            recs.append({
                "day": d,
                "active_contract": active,
                "fwd_close": float(daily[active].at[d, "fwd_close"]),
                "n_bars": int(daily[active].at[d, "n_bars"]),
            })
        df = pd.DataFrame(recs)
        is_sw = df["active_contract"].ne(df["active_contract"].shift(1)) & (df.index > 0)
        df["switch"] = is_sw.to_numpy()
        per_asset[asset] = df
        notes[asset] = {
            "n_contracts": len(codes), "contracts": codes,
            "n_contracts_with_data": len(daily),
            "expiry_by_contract": {c: str(expiry[c].date()) for c in sorted(expiry)},
            "first": str(all_days[0].date()) if all_days else None,
            "last": str(all_days[-1].date()) if all_days else None,
        }
    return per_asset, notes


# --------------------------------------------------------------------------
# 3) long-таблица + roll_1d/roll_5d
# --------------------------------------------------------------------------

def build_long(per_asset, spot) -> pd.DataFrame:
    rows = []
    for asset in ASSETS:
        df = per_asset[asset].copy()
        sp = spot[asset]
        df["spot_close"] = [float(sp[pd.Timestamp(d)]) if pd.Timestamp(d) in sp.index
                            else float("nan") for d in df["day"]]
        prev_f = df["fwd_close"].shift(1)
        prev_s = df["spot_close"].shift(1)
        df["prv_ok"] = df.index > 0
        fwd_r = df["fwd_close"] / prev_f - 1.0
        sp_r = df["spot_close"] / prev_s - 1.0
        sw = df["switch"]
        good1 = df["prv_ok"] & ~sw & pd.notna(prev_f) & pd.notna(prev_s) \
            & pd.notna(fwd_r) & pd.notna(sp_r)
        df["roll_1d"] = np.where(good1, fwd_r - sp_r, np.nan)

        def roll5(i: int) -> float:
            j = i - 5
            if j < 0:
                return float("nan")
            if bool(df["switch"].iloc[j + 1:i + 1].any()):
                return float("nan")
            f0, f1 = float(df["fwd_close"].iloc[j]), float(df["fwd_close"].iloc[i])
            s0, s1 = float(df["spot_close"].iloc[j]), float(df["spot_close"].iloc[i])
            if not (np.isfinite(f0) and np.isfinite(f1) and np.isfinite(s0) and np.isfinite(s1)):
                return float("nan")
            return (f1 / f0 - 1.0) - (s1 / s0 - 1.0)

        df["roll_5d"] = [roll5(i) for i in range(len(df))]
        df["asset"] = asset
        rows.append(df[["asset", "day", "fwd_close", "active_contract", "n_bars",
                        "switch", "spot_close", "roll_1d", "roll_5d", "prv_ok"]])
    out = pd.concat(rows, ignore_index=True)
    # детерминированная сортировка: asset(по порядку ASSETS), затем day
    order = {a: i for i, a in enumerate(ASSETS)}
    out = out.assign(_o=[order[a] for a in out["asset"]])
    out = out.sort_values(["_o", "day"], kind="stable").drop(columns="_o").reset_index(drop=True)
    out["day"] = pd.to_datetime(out["day"])
    assert out["day"].max().date() <= CUT_DAY.date(), "day.max() > 2025-04-23 (test сожжён!)"
    return out


# --------------------------------------------------------------------------
# 4) независимая ручная сверка: SBER 2020-02-03
# --------------------------------------------------------------------------

def manual_check(per_asset, spot):
    """Независимая перепроверка active/fwd_close для пары дней SBER + GAZP."""
    test_days = {"SBER": "2020-02-03", "GAZP": "2021-06-01"}
    res = {}
    for asset, D in test_days.items():
        pref = {"SBER": "SR", "GAZP": "GZ"}[asset]
        ds = pd.Timestamp(D)
        # независимо: перечитать файлы, пересчитать день и последний бар
        best = None
        for c in (FUT / "").iterdir():
            if not (c.is_dir() and c.name.startswith(pref)):
                continue
            df = pd.read_parquet(c / "1m.parquet")
            day = (df["begin"] + MSK).dt.normalize().dt.date.astype("datetime64[ns]")
            sub = df[day == ds]
            if len(sub) == 0:
                continue
            sub = sub.sort_values("begin", kind="stable")
            exp = pd.Timestamp(pd.Timestamp(day.max()).normalize())
            k = (exp, c.name)
            if best is None or k < best[0]:
                best = (k, float(sub["close"].iloc[-1]), int(len(sub)))
        assert np.datetime64(ds, "ns") in set(per_asset[asset]["day"].values), \
            f"{asset} {D} нет строки"
        row = per_asset[asset][per_asset[asset]["day"] == ds].iloc[0]
        exp, cclose, cnbars = best
        resid = abs(float(row["fwd_close"]) - cclose)
        res[D] = {
            "active_contract": str(row["active_contract"]),
            "independent_active": str(best[0][1]),
            "fwd_close_stored": float(row["fwd_close"]),
            "fwd_close_raw_1m": cclose,
            "abs_diff": resid,
            "n_bars_raw": cnbars,
            "match": bool(resid < 1e-6),
        }
    return res


# --------------------------------------------------------------------------
# 5) сборка и отчёты
# --------------------------------------------------------------------------

def main() -> int:
    t0 = time.time()
    spot, spot_notes = load_spot()
    per_asset, fut_notes = build_futures()
    long = build_long(per_asset, spot)
    manual = manual_check(per_asset, spot)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (REPORT.parent).mkdir(parents=True, exist_ok=True)
    parquet_path = OUT_DIR / "daily.parquet"
    long.to_parquet(parquet_path, index=False)
    sha = sha256_bytes(parquet_path.read_bytes())

    n_rows = int(len(long))
    by_year_asset = {}
    for (a, y), v in long.groupby([long["asset"], long["day"].dt.year]):
        by_year_asset.setdefault(str(a), {})[str(int(y))] = int(len(v))
    n_switch = int(long["switch"].sum())
    n_switch_asset = {str(a): int(g["switch"].sum())
                      for a, g in long.groupby("asset")}
    n_nan_r1 = int(long["roll_1d"].isna().sum())
    n_nan_r5 = int(long["roll_5d"].isna().sum())
    coverage = {}
    for a, g in long.groupby("asset"):
        coverage[str(a)] = {"n_rows": int(len(g)),
                            "first": str(g["day"].min().date()),
                            "last": str(g["day"].max().date()),
                            "n_switch": int(g["switch"].sum())}

    def row_dict(r) -> dict:
        out = {}
        for k, v in r.items():
            if k == "day":
                out[k] = str(v)
            elif k == "switch":
                out[k] = bool(v)
            elif k in ("active_contract", "asset"):
                out[k] = str(v)
            else:
                out[k] = None if pd.isna(v) else float(v)
        return out

    examples = {}
    for a in ASSETS:
        g = long[long["asset"] == a]
        first = g.iloc[0]
        mid = g.iloc[len(g) // 2]
        examples[a] = {"first_row": row_dict(first), "mid_row": row_dict(mid)}

    sr_gz_ranges = {}
    for asset in ("SBER", "GAZP"):
        pref = PREFIXES[asset]
        for c in sorted((FUT / "").iterdir()):
            if not (c.is_dir() and c.name.startswith(pref)):
                continue
            g, exp = contract_daily(c / "1m.parquet", c.name)
            sr_gz_ranges[c.name] = {
                "expiry_est": str(exp.date()),
                "first_cut": str(g.index.min().date()) if len(g) else None,
                "last_cut": str(g.index.max().date()) if len(g) else None,
                "n_days_cut": int(len(g)),
            }
    lk_count = len([c for c in (FUT / "").iterdir() if c.is_dir() and c.name.startswith("LK")])

    manifest = {
        "kind": "G7 futures daily long-table (N3 cross-asset, SIGNAL-RESET rev.3)",
        "cut_day": str(CUT_DAY.date()),
        "n_test_read": 0,
        "daily_parquet": {
            "path": str(parquet_path.relative_to(ROOT)),
            "sha256": sha,
            "n_rows": n_rows,
            "columns": list(long.columns),
        },
        "coverage_by_year_asset": by_year_asset,
        "coverage_by_asset": coverage,
        "n_switch_total": n_switch,
        "n_switch_by_asset": n_switch_asset,
        "n_nan_roll_1d": n_nan_r1,
        "n_nan_roll_5d": n_nan_r5,
        "spot": spot_notes,
        "futures": fut_notes,
        "manual_check": manual,
        "lk_contracts_found": lk_count,
        "git_sha": git_rev(),
        "build_script": "data/processed/datasets/g7-fut-daily-20261230/build_g7.py",
        "reproduce": r"& .\.venv\Scripts\python.exe data\processed\datasets\g7-fut-daily-20261230\build_g7.py",
        "date": "2026-12-30",
        "elapsed_s": round(time.time() - t0, 1),
    }

    (OUT_DIR / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=1, sort_keys=True, default=str),
        encoding="utf-8")

    payload = json.dumps({k: v for k, v in manifest.items() if k != "elapsed_s"},
                         sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")
    manifest["payload_sha256"] = sha256_bytes(payload)

    report = {
        "title": "G7 фьючерс-артефакт (N3 кросс-актив) — детерминированный дневной",
        "n_rows": n_rows,
        "n_switch": n_switch,
        "n_nan_roll_1d": n_nan_r1,
        "n_nan_roll_5d": n_nan_r5,
        "coverage_by_year_asset": by_year_asset,
        "examples": examples,
        "sr_gz_contract_ranges": sr_gz_ranges,
        "lk_contracts_found": lk_count,
        "manual_check": manual,
        "manifest_sha256": sha,
        "git_sha": manifest["git_sha"],
    }
    (REPORT.parent / f"{REPORT.name}.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=1, sort_keys=True, default=str),
        encoding="utf-8")

    md = []
    md.append("# G7 фьючерс-артефакт (N3 кросс-актив) — детерминированный дневной")
    md.append(f"`daily.parquet` sha256 `{sha[:16]}…` · n_rows **{n_rows}** · "
              f"switch **{n_switch}** · NaN roll_1d **{n_nan_r1}** · NaN roll_5d **{n_nan_r5}** · "
              f"LK-контрактов: **{lk_count}** · n_test=0 · cut ≤ {CUT_DAY.date()}")
    md.append("")
    md.append("## Покрытие по (asset, год): строки")
    md.append("| asset | год | n |")
    md.append("|---|---|---:|")
    for a in ASSETS:
        for y in sorted(by_year_asset.get(a, {})):
            md.append(f"| {a} | {y} | {by_year_asset[a][y]} |")
    md.append("")
    md.append("## Примеры строк")
    for a in ASSETS:
        e = examples[a]["first_row"]
        md.append(f"- **{a}** first: day {e['day']} · fwd_close {e['fwd_close']:.4f} · "
                  f"active {e['active_contract']} · n_bars {e['n_bars']} · switch {e['switch']} · "
                  f"spot_close {e['spot_close']:.2f}")
    md.append("")
    md.append("## Ручная сверка (независимо из сырых 1m)")
    md.append("| day | активный (stored) | активный (raw) | fwd_close stored | fwd_close raw | |")
    md.append("|---|---|---|---|---:|---:|")
    for D, m in manual.items():
        md.append(f"| {D} | {m['active_contract']} | {m['independent_active']} | "
                  f"{m['fwd_close_stored']} | {m['fwd_close_raw_1m']} | "
          f"{'✓ match' if m['match'] else '✗ MISMATCH'} |")
    md.append("")
    md.append("## Контракты SR/GZ (date-range ≤ cut, экспирация-оценка = последняя дата файла)")
    md.append("| контракт | expiry_est | first_cut | last_cut | n_days |")
    md.append("|---|---|---|---|---:|")
    for code, r in sr_gz_ranges.items():
        md.append(f"| {code} | {r['expiry_est']} | {r['first_cut']} | {r['last_cut']} | {r['n_days_cut']} |")
    md.append("")
    md.append("## Воспроизведение")
    md.append("```powershell")
    md.append(manifest["reproduce"])
    md.append("```")
    (REPORT.parent / f"{REPORT.name}.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    # перепишем manifest уже с payload_sha
    (OUT_DIR / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=1, sort_keys=True, default=str),
        encoding="utf-8")

    print(f"n_rows={n_rows} switch={n_switch} nan_r1={n_nan_r1} nan_r5={n_nan_r5} "
          f"manual={json.dumps(manual, ensure_ascii=False)} elapsed={manifest['elapsed_s']}с")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
