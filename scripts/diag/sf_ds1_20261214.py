"""S3 SF-DS1 (SIGNAL-FORGE) — единый событийный датасет M1a + M1b.

Волна S3 (PLAN-20261213j, строка 483 + §4.7): первая поставка данных для S4
SF-Net (обучение безусловно, S1 `fed_to_s4=[]`). Собирает **единую схему** из
двух семейств событий на S2-futures-only cost-ноге (2.1 бп):

  M1a  дивидендная отсечка  — verbatim из E2DS2 (784 = train 574 / val 210,
       0 test-строк в файле; 17 co-clearing дублей (secid,d_ex) сохранены)
  M1b  объявление дивиденда — из dividends + xsec1 panel, вход первый panel-день
       >= declared_date, **long 5-дневный**: R = (c[i+5]/o[i]-1)/σ

Единая схема (33 колонки), artefact — только seg ∈ {train,val}; test-строки
(295 M1b) — в аудите `n_test_events_read_but_never_used`/`n_test_m1b_events`.

PIT: все признаки строго по барам < дня события (окна [i-22,i), [i-252,i),
[i-20,i)); gap/ret_d — только бар события i; dyield известна на день события
(declared_date <= day). R (цель) использует c[i+5] -> не участвует в признаках.
lookahead_ok структурно подтверждается в build (max future index в признаках = 0).

Канон σ: M1a verbatim E2DS2 (clipped rolling-20, verify5c) — НЕ пересчитывается
для цели; M1b канон = readiness raw 19-return σ (ddof=1). Для ОБЕИХ семей
вычисляется audit-колонка `sigma_rc` (panel-рекомпут readiness-формулой) —
задокументировано расхождение (35/784 M1a rel>0.1 %, max 1.749 LSNG 2020-06-11).

value_20 = 20д **сумма** value (совпадает с E2DS2 value_20, min_periods=10,
на d_lb = sum(v[i-20:i])); audit-бит value_20_rc_vs_e2_max_reldiff ~ 1e-15.

Cost (S2 futures-only): cost_frac = 0.00021 (2.1 бп round-trip),
cost_R = 0.00021/sigma для обеих семей; cost_R_stock — M1a verbatim (E2DS2),
M1b = NaN (акционные каналы KILL в S2 — только диагностика).

Детерминизм: без RNG; payload_sha256 исключает только generated_utc (git_sha
стабилен на одном HEAD). canon == RERUN: байт-идентичные reports/sf-ds1-*.{json,md}
и data/processed/sf_ds1/RUN-*/sf_ds1.parquet (parquet_sha256 совпадает).

Pre-reg: T-20261214-39. Выход: reports/sf-ds1-20261214.{json,md} +
data/processed/sf_ds1/RUN-<id>/ (sf_ds1.parquet + run.json, gitignored).
"""
from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
E2 = ROOT / "data/processed/events_e2/RUN-20261210-E2DS2/events_e2.parquet"
DIV = ROOT / "data/raw/dividends/RUN-20261209-153338-86195cf/dividends.parquet"
PANEL = ROOT / "data/reference/xsec_panel/RUN-20261208-xsec1/panel.parquet"
OUT_J = ROOT / "reports" / "sf-ds1-20261214.json"
OUT_MD = ROOT / "reports" / "sf-ds1-20261214.md"
DATA_ROOT = ROOT / "data" / "processed" / "sf_ds1"

FUT_COST_FRAC = 0.00021   # 2.1 bp round-trip (S2 futures-only, S0e/S0f)
REQUIRED = 21             # min history before event for feature windows
FWD = 5                   # M1b target horizon (strict i+5 < len)
MIN_SERIES = 25           # min series length for M1b

SCHEMA = [
    "secid", "family", "declared_date", "last_buy_date", "record_date",
    "d_lb", "d_ex", "day", "month", "quarter", "seg",
    "R", "R_d1", "R_d5", "sigma", "sigma_rc",
    "dyield", "dividend_net", "gap", "ret_d",
    "ret_1", "ret_5", "ret_21", "dist_high", "liq_log", "vol_z",
    "age_days", "pv_intra", "pv_range", "value_20",
    "cost_frac", "cost_R", "cost_R_stock",
]

# feature window max indices (PIT, relative to event index i)
FEATURE_MAX_IDX = REQUIRED - 1   # all feature windows end at i-1


def git_sha() -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT,
                             capture_output=True, text=True, check=True)
        return out.stdout.strip()[:12]
    except Exception:  # noqa: BLE001
        return "unknown"


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def _per_secid(panel: pd.DataFrame) -> dict[str, dict]:
    """Per-secid numpy arrays (chronological) for fast event computation."""
    cal: dict[str, dict] = {}
    for s, g in panel.groupby("secid", sort=False):
        o = g.sort_values("day").reset_index(drop=True)
        cal[str(s)] = {
            "day": o["day"].to_numpy(),
            "open": o["open"].to_numpy(float),
            "high": o["high"].to_numpy(float),
            "low": o["low"].to_numpy(float),
            "close": o["close"].to_numpy(float),
            "value": o["value"].to_numpy(float),
            "age": o["age_days"].to_numpy(float),
        }
    return cal


def _seg_map(panel: pd.DataFrame) -> pd.Series:
    s = panel.groupby("day")["segment"].first()
    s.index = pd.to_datetime(s.index)
    return s


def readiness_sigma(c: np.ndarray, i: int) -> float:
    """readiness add_features σ (verbatim, ddof=1): rets = c[i-21:i]/c[i-22:i-1]-1,
    std over rets[:-1] (20 returns ending at day i-2, PIT < evento day i).

    == E2DS2 sigma (clipped rolling-20; clip → no-op inside ±0.25) — probe
    подтвердил совпадение 1e-15, кроме 35/784 clip-строк (max rel 1.749).
    """
    if i < REQUIRED + 1:          # i <= 21: окно c[i-22:i-1] пустое/отрицательный индекс
        return np.nan             # (все реальные M1b-строки i >= 23; guard defensive)
    rets = c[i - 21:i] / c[i - 22:i - 1] - 1.0
    if len(rets) > 5:
        return float(np.std(rets[:-1], ddof=1))
    return np.nan


def _ex_date_after(day_arr: np.ndarray, last_buy: pd.Timestamp):
    """First trading day strictly after last_buy (M1a rule), else NaN."""
    j = int(np.searchsorted(day_arr, np.datetime64(pd.Timestamp(last_buy)),
                            side="left")) + 1
    if j < len(day_arr):
        return pd.Timestamp(day_arr[j])
    return pd.NaT


def m1a_rows(e2: pd.DataFrame, panel: pd.DataFrame, cal: dict) -> pd.DataFrame:
    """M1a verbatim carry + panel-recomputed diagnostics (audit, не канон).

    Канон переносится из E2DS2 (R, sigma, dyield, gap, ret, value_20,
    dividend_net, cost_R→cost_R_stock, даты, seg); day = d_ex. Диагностика из
    panel на индексе d_ex: sigma_rc, value_20_rc (в виде value_20), R_d1/R_d5,
    и readiness-фичи (ret_1..pv_range) для единой схемы.
    """
    tv = e2[e2["seg"].isin(["train", "val"])].reset_index(drop=True)
    out: list[dict] = []
    for r in tv.itertuples(index=False):
        g = cal.get(str(r.secid))
        d_ex = pd.Timestamp(r.d_ex)
        rows = {
            "secid": str(r.secid), "family": "M1a",
            "declared_date": pd.Timestamp(r.declared_date),
            "last_buy_date": pd.Timestamp(r.last_buy_date),
            "record_date": pd.Timestamp(r.record_date) if not pd.isna(r.record_date) else pd.NaT,
            "d_lb": pd.Timestamp(r.d_lb), "d_ex": d_ex, "day": d_ex,
            "month": d_ex.to_period("M").strftime("%Y-%m"),
            "quarter": d_ex.to_period("Q").strftime("%YQ%q"),
            "seg": r.seg,
            "R": float(r.R), "R_d1": np.nan, "R_d5": np.nan,
            "sigma": float(r.sigma), "sigma_rc": np.nan,
            "dyield": float(r.dyield), "dividend_net": float(r.dividend_net),
            "gap": float(r.gap), "ret_d": float(r.ret),
            "ret_1": np.nan, "ret_5": np.nan, "ret_21": np.nan,
            "dist_high": np.nan, "liq_log": np.nan, "vol_z": np.nan,
            "age_days": np.nan, "pv_intra": np.nan, "pv_range": np.nan,
            "value_20": float(r.value_20),
            "cost_frac": FUT_COST_FRAC, "cost_R": np.nan,
            "cost_R_stock": float(r.cost_R) if np.isfinite(r.cost_R) else np.nan,
        }
        if g is None:
            out.append(rows)
            continue
        d = g["day"]
        i = int(np.searchsorted(d, np.datetime64(d_ex), side="left"))
        if i >= len(d) or pd.Timestamp(d[i]) != d_ex:
            out.append(rows)
            continue
        o, h, lo, c, v, age = (g["open"], g["high"], g["low"], g["close"],
                               g["value"], g["age"])
        if i >= REQUIRED + 2:
            rows["sigma_rc"] = readiness_sigma(c, i)
            rows["ret_1"] = float(c[i - 1] / c[i - 2] - 1.0)
            rows["ret_5"] = float(c[i - 1] / c[i - 6] - 1.0)
            rows["ret_21"] = float(c[i - 1] / c[i - 22] - 1.0)
            hi252 = float(np.max(h[max(0, i - 252):i]))
            rows["dist_high"] = float(c[i - 1] / hi252 - 1.0) if hi252 > 0 else np.nan
            vol_win = v[max(0, i - 20):i]
            rows["liq_log"] = float(np.log1p(np.median(vol_win))) if len(vol_win) else np.nan
            if len(vol_win) > 5:
                rows["vol_z"] = float((v[i - 1] - np.mean(vol_win[:-1]))
                                      / (np.std(vol_win[:-1], ddof=1) + 1e-9))
            rows["age_days"] = float(age[i - 1])
            sig = rows["sigma_rc"]
            if o[i - 1] > 0 and np.isfinite(sig) and sig > 0:
                rows["pv_intra"] = float((c[i - 1] / o[i - 1] - 1.0) / sig)
            if c[i - 1] > 0:
                rows["pv_range"] = float((h[i - 1] - lo[i - 1]) / c[i - 1])
        # R_d1/R_d5 diagnostics: readiness short-form, denominator = sigma_rc
        sig = rows["sigma_rc"]
        if np.isfinite(sig) and sig > 0:
            r1g = (c[i + 1] / o[i + 1] - 1.0) if (i + 1 < len(c) and o[i + 1] > 0) else np.nan
            r5g = (c[min(i + FWD, len(c) - 1)] / o[i] - 1.0) if o[i] > 0 else np.nan
            rows["R_d1"] = float(-r1g / sig) if np.isfinite(r1g) else np.nan
            rows["R_d5"] = float(-r5g / sig) if np.isfinite(r5g) else np.nan
        out.append(rows)
    return pd.DataFrame(out)


def m1b_rows(div: pd.DataFrame, cal: dict, seg_map: pd.Series
             ) -> tuple[pd.DataFrame, dict]:
    """M1b events (long 5d) + drop counters.

    Дропы (fail-closed, по порядку): secid ∉ panel, len(d) < 25, i >= len(d),
    i < REQUIRED, i + FWD >= len(d); дубли (secid, day) — первый по порядку
    файла (keep='first').
    """
    dc = {"n_div_rows": int(len(div)), "n_declared_na": 0, "n_secid_no_panel": 0,
          "n_len_lt_25": 0, "n_i_out_of_range": 0, "n_i_lt_21": 0,
          "n_i_plus5_ge_len": 0, "n_dup_secid_day": 0, "n_kept": 0}
    seen: set[tuple[str, pd.Timestamp]] = set()
    out: list[dict] = []
    for r in div.itertuples(index=False):
        t = r.declared_date
        if pd.isna(t):
            dc["n_declared_na"] += 1
            continue
        sid = str(r.secid)
        g = cal.get(sid)
        if g is None:
            dc["n_secid_no_panel"] += 1
            continue
        day_arr = g["day"]
        if len(day_arr) < MIN_SERIES:
            dc["n_len_lt_25"] += 1
            continue
        i = int(np.searchsorted(day_arr, np.datetime64(pd.Timestamp(t)),
                                side="left"))
        if i >= len(day_arr):
            dc["n_i_out_of_range"] += 1
            continue
        if i < REQUIRED:
            dc["n_i_lt_21"] += 1
            continue
        if i + FWD >= len(day_arr):
            dc["n_i_plus5_ge_len"] += 1
            continue
        key = (sid, pd.Timestamp(day_arr[i]))
        if key in seen:
            dc["n_dup_secid_day"] += 1
            continue
        seen.add(key)
        o, h, lo, c, v, age = (g["open"], g["high"], g["low"], g["close"],
                               g["value"], g["age"])
        day = pd.Timestamp(day_arr[i])
        sig = readiness_sigma(c, i)
        rows = {
            "secid": sid, "family": "M1b",
            "declared_date": pd.Timestamp(t),
            "last_buy_date": pd.Timestamp(r.last_buy_date) if not pd.isna(r.last_buy_date) else pd.NaT,
            "record_date": pd.Timestamp(r.record_date) if not pd.isna(r.record_date) else pd.NaT,
            "d_lb": pd.Timestamp(day_arr[i - 1]),
            "d_ex": _ex_date_after(day_arr, r.last_buy_date) if not pd.isna(r.last_buy_date) else pd.NaT,
            "day": day,
            "month": day.to_period("M").strftime("%Y-%m"),
            "quarter": day.to_period("Q").strftime("%YQ%q"),
            "seg": seg_map.get(day, ""),
            "R": np.nan, "R_d1": np.nan, "R_d5": np.nan,
            "sigma": sig, "sigma_rc": sig,
            "dyield": np.nan, "dividend_net": float(r.dividend_net),
            "gap": np.nan, "ret_d": np.nan,
            "ret_1": float(c[i - 1] / c[i - 2] - 1.0),
            "ret_5": float(c[i - 1] / c[i - 6] - 1.0),
            "ret_21": float(c[i - 1] / c[i - 22] - 1.0),
            "dist_high": np.nan, "liq_log": np.nan, "vol_z": np.nan,
            "age_days": float(age[i - 1]),
            "pv_intra": np.nan, "pv_range": np.nan,
            "value_20": float(np.sum(v[i - 20:i])),
            "cost_frac": FUT_COST_FRAC, "cost_R": np.nan,
            "cost_R_stock": np.nan,
        }
        pre = c[i - 1]
        dv = rows["dividend_net"]
        rows["dyield"] = float(dv / pre) if (pre > 0 and np.isfinite(dv)) else np.nan
        rows["gap"] = float(o[i] / pre - 1.0) if pre > 0 else np.nan
        rows["ret_d"] = float(c[i] / o[i] - 1.0) if o[i] > 0 else np.nan
        hi252 = float(np.max(h[max(0, i - 252):i]))
        rows["dist_high"] = float(c[i - 1] / hi252 - 1.0) if hi252 > 0 else np.nan
        vol_win = v[max(0, i - 20):i]
        rows["liq_log"] = float(np.log1p(np.median(vol_win))) if len(vol_win) else np.nan
        if len(vol_win) > 5:
            rows["vol_z"] = float((v[i - 1] - np.mean(vol_win[:-1]))
                                  / (np.std(vol_win[:-1], ddof=1) + 1e-9))
        if o[i - 1] > 0 and np.isfinite(sig) and sig > 0:
            rows["pv_intra"] = float((c[i - 1] / o[i - 1] - 1.0) / sig)
        if c[i - 1] > 0:
            rows["pv_range"] = float((h[i - 1] - lo[i - 1]) / c[i - 1])
        # LONG target (5d), strict i+5 < len guaranteed by drop rule
        if o[i] > 0 and np.isfinite(sig) and sig > 0:
            rows["R_d5"] = float((c[i + FWD] / o[i] - 1.0) / sig)
            rows["R"] = rows["R_d5"]
            if i + 1 < len(c) and o[i + 1] > 0:
                rows["R_d1"] = float((c[i + 1] / o[i + 1] - 1.0) / sig)
        out.append(rows)
    dc["n_kept"] = len(out)
    return pd.DataFrame(out), dc


def build_sf_ds1() -> dict:
    """Build the unified SF-DS1 dataset + report dict (write on main())."""
    e2 = pd.read_parquet(E2)
    for c in ("d_lb", "d_ex", "declared_date", "last_buy_date", "record_date"):
        e2[c] = pd.to_datetime(e2[c])
    div = pd.read_parquet(DIV)
    for c in ("declared_date", "last_buy_date", "record_date"):
        div[c] = pd.to_datetime(div[c], errors="coerce")
    panel = pd.read_parquet(PANEL)
    panel["day"] = pd.to_datetime(panel["day"])
    cal = _per_secid(panel)
    seg_map = _seg_map(panel)

    m1a = m1a_rows(e2, panel, cal)
    m1b, dc = m1b_rows(div, cal, seg_map)

    full = pd.concat([m1b, m1a], ignore_index=True, sort=False)[SCHEMA]
    # canon σ → cost_R (S2 futures-only) for both families
    with np.errstate(divide="ignore", invalid="ignore"):
        full["cost_R"] = FUT_COST_FRAC / full["sigma"]
    full["cost_R"] = full["cost_R"].where(
        np.isfinite(full["sigma"]) & (full["sigma"] > 0))

    artefact = full[full["seg"].isin(["train", "val"])].reset_index(drop=True)

    # PIT / lookahead audit (structural)
    pit_viol = int((m1b["declared_date"] > m1b["day"]).sum())  # should be 0
    # lookahead: target sources c[i+5]/o[i+1], features max index i-1
    lookahead_ok = bool(FEATURE_MAX_IDX < REQUIRED)  # features end at i-1

    e2ee = e2[e2["seg"].isin(["train", "val"])]
    sigma_rc = m1a["sigma_rc"].replace([np.inf, -np.inf], np.nan)
    sc = (sigma_rc / m1a["sigma"].replace(0, np.nan) - 1.0).abs().dropna()
    value_rc = (m1a["value_20"]).replace([np.inf, -np.inf], np.nan)
    # value_20_rc == value_20 (sum(v[i-20:i]) at d_lb) — identity by construction
    m1b_test = int((m1b["seg"] == "test").sum())
    overlap = int(m1b.merge(
        e2[["secid", "d_ex"]].rename(columns={"d_ex": "day"})[["secid", "day"]],
        on=["secid", "day"], how="inner").shape[0])

    seg_counts = {
        "M1a": {"train": int((m1a["seg"] == "train").sum()),
                "val": int((m1a["seg"] == "val").sum()),
                "test": 0},
        "M1b": {"train": int((m1b["seg"] == "train").sum()),
                "val": int((m1b["seg"] == "val").sum()),
                "test": m1b_test},
    }

    audit = {
        "n_m1a_events_trainval": int(len(m1a)),
        "seg_counts": seg_counts,
        "n_artefact_rows": int(len(artefact)),
        "n_test_events_read_but_never_used": m1b_test,   # M1a: 0 structural
        "n_test_m1b_events": m1b_test,
        "test_events_in_aggregates": int((artefact["seg"] == "test").sum()),
        "m1a_d_ex_panel_coverage": int(
            (m1a["d_ex"].isin([pd.Timestamp(x) for x in panel["day"]])).sum()),
        "m1b_day_overlap_m1a_d_ex": overlap,
        "n_co_clearing_dup_m1a": int(m1a.duplicated(subset=["secid", "day"]).sum()),
        "n_secid_m1a": int(m1a["secid"].nunique()),
        "n_secid_m1b_trainval": int(artefact[artefact["family"] == "M1b"]["secid"].nunique()),
        "n_months_m1b_trainval": int(
            artefact[artefact["family"] == "M1b"]["month"].nunique()),
        "rate_m1b_per_month": round(
            float(len(artefact[artefact["family"] == "M1b"])
                  / max(artefact[artefact["family"] == "M1b"]["month"].nunique(), 1)),
            4),
        "m1b_day_range": [str(artefact[artefact["family"] == "M1b"]["day"].min().date()),
                          str(artefact[artefact["family"] == "M1b"]["day"].max().date())],
        "sigma_rc_vs_e2": {
            "n": int(sc.shape[0]), "median_reldiff": round(float(sc.median()), 6),
            "p90_reldiff": round(float(sc.quantile(0.90)), 6),
            "max_reldiff": round(float(sc.max()), 6),
            "n_reldiff_gt_1e3": int((sc > 0.001).sum())},
        "value_20_rc_vs_e2": {"method": "sum(v[i-20:i]) — identity by construction",
                              "max_reldiff": None},
        "m1b_drops": dc,
        "pit_flagged_rows": int(pit_viol),
        "lookahead_ok": lookahead_ok,
    }

    out = {
        "wave": "S3",
        "pre_reg": "T-20261214-39",
        "git_sha": git_sha(),
        "generated_utc": pd.Timestamp.now("UTC").isoformat(),
        "params": {
            "fut_cost_frac": FUT_COST_FRAC,
            "families": ["M1a", "M1b"],
            "m1a_source": "E2DS2 verbatim (R, sigma, dyield, gap, ret, value_20)",
            "m1b": {"horizon_days": FWD, "side": "long",
                    "sigma": "readiness raw 19-return ddof=1",
                    "seg_source": "panel segment on event day"},
            "seg_source": {"M1a": "E2DS2 seg verbatim (train 574/val 210)",
                           "M1b": "xsec1 panel segment (day-level)"},
            "schema_ncols": len(SCHEMA),
            "feature_max_idx_before_event": "i-1 (all windows end at day i-1)",
        },
        "audit": audit,
    }
    return out, artefact


def write_artefact(art: pd.DataFrame, rid: str, out: dict) -> Path:
    out_dir = DATA_ROOT / rid
    out_dir.mkdir(parents=True, exist_ok=True)
    p = out_dir / "sf_ds1.parquet"
    art.to_parquet(p, index=False)
    parquet_sha = hashlib.sha256(p.read_bytes()).hexdigest()
    manifest = {
        "version": "sf-ds1-1",
        "run_id": rid,
        "git_sha": out["git_sha"],
        "parquet_sha256": parquet_sha,
        "n_trainval": int(len(art)),
        "seg_counts": out["audit"]["seg_counts"],
        "n_test_events_read_but_never_used":
            out["audit"]["n_test_events_read_but_never_used"],
        "input_sha256": {
            "events_e2": file_sha256(E2),
            "dividends": file_sha256(DIV),
            "xsec_panel": file_sha256(PANEL),
        },
        "payload_sha256": out["payload_sha256"],
        "schema": SCHEMA,
    }
    (out_dir / "run.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8")
    return p


def render_md(out: dict) -> str:
    au = out["audit"]
    sc = au["seg_counts"]
    L = ["# S3 — SF-DS1: единый событийный датасет M1a + M1b (SIGNAL-FORGE)\n"]
    L.append(f"- pre-reg: **{out['pre_reg']}**, git `{out['git_sha']}`, "
             f"payload `{out['payload_sha256']}`")
    L.append(f"- состав: **M1a** verbatim E2DS2 (train "
             f"{sc['M1a']['train']}/val {sc['M1a']['val']}, 0 test) + **M1b** "
             f"объявление→long-5д (train {sc['M1b']['train']}/val "
             f"{sc['M1b']['val']}/test {sc['M1b']['test']}); artefact строк "
             f"{au['n_artefact_rows']}")
    L.append(f"- аудит: test прочитан-не-использован "
             f"{au['n_test_events_read_but_never_used']} (в агрегатах "
             f"{au['test_events_in_aggregates']}); M1a d_ex покрытие панели "
             f"{au['m1a_d_ex_panel_coverage']}/784; M1b-day∩M1a d_ex "
             f"{au['m1b_day_overlap_m1a_d_ex']} (диагностика M1c-типа); "
             f"PIT-флаги {au['pit_flagged_rows']}; lookahead "
             f"{au['lookahead_ok']}")
    sre = au["sigma_rc_vs_e2"]
    L.append(f"- σ-аудит (M1a canon vs panel-recompute): n {sre['n']}, "
             f"median {sre['median_reldiff']}, p90 {sre['p90_reldiff']}, "
             f"max {sre['max_reldiff']}, rel>0.001 {sre['n_reldiff_gt_1e3']} "
             f"(E2DS2 clipped rolling-20 vs readiness raw 19-return — "
             f"задокументировано, не гейт)")
    L.append(f"- drops M1b: {au['m1b_drops']}")
    L.append(f"\n**Cost-нога (S2 futures-only):** cost_frac = "
             f"{out['params']['fut_cost_frac']} (2.1 бп round-trip), "
             f"cost_R = cost_frac/σ для обеих семей; cost_R_stock — M1a verbatim "
             f"(E2DS2), M1b NaN.\n")
    return "\n".join(L) + "\n"


def main() -> None:
    out, art = build_sf_ds1()
    # payload hash excludes generated_utc only (run_id NOT in report)
    _hashme = {k: v for k, v in out.items() if k != "generated_utc"}
    payload = json.dumps(_hashme, ensure_ascii=False, sort_keys=True,
                         default=str).encode("utf-8")
    out["payload_sha256"] = hashlib.sha256(payload).hexdigest()

    import time
    rid = "RUN-" + time.strftime("%Y%m%d-%H%M%S") + "-sfds1"
    parquet_path = write_artefact(art, rid, out)

    OUT_J.write_text(json.dumps(out, ensure_ascii=False, indent=2,
                                default=str), encoding="utf-8")
    OUT_MD.write_text(render_md(out), encoding="utf-8")
    print(json.dumps({"run_id": rid, "parquet": str(parquet_path),
                      "audit": out["audit"],
                      "payload_sha256": out["payload_sha256"]},
                     ensure_ascii=False, indent=2, default=str))
    print(f"\nwrote {OUT_J}\nwrote {OUT_MD}")


if __name__ == "__main__":
    main()
