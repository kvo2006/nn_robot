"""G9 dataset — L3 «дневной масштаб» (PLAN-20261230, рычаг L3, ADR-0078),
чисто дневной набор + своя модель на той же сетке g5.

Собирает ТОЛЬКО ``features.raw`` + ``feature_names.json`` + ``manifest.json`` на той же
валидной сетке, что ``g5-20261230`` (``index.parquet`` — 1 197 705 строк, сорт
(secid, day, hour)). index/targets/folds НЕ дублируются (реюз g5/cvext целиком).

* 20 фич дневного масштаба (все как-of close пред. торг. дня D-1, PIT):
    per-name 11: mom_5d / mom_20d / mom_63d / prev_ret / dist_52w_hi / dist_52w_lo /
                 std_5d / std_20d / vol_trend_5d / log_turn_20d / ex_10d_flag;
    cross-sec 3: xr_mom_5d / xr_mom_20d / xr_prev_ret (rank в [0,1] внутри дня);
    market    6: imoex_ret_5d / imoex_ret_20d / imoex_vol_5d / imoex_vol_20d /
                 breadth_d1 / breadth_5d (реюз g7-построителя).
* Источник дневных серий — dividend-adjusted close/оборот/F_day из канонической
  adjusted-панели (ADR-0071), то же, что у g5/g7 — консистентно с судьёй (нет
  train/serve skew по цене). Реюз ``g7_dataset_20261230.build_panel_daily`` и
  ``build_market_features`` (доказанный построитель).
* ``day <= 2025-04-23`` (assert), n_test=0. CPU-only, без RNG; canon == RERUN побайтово.
* day-константность: для каждой (secid, day) все 20 фич НЕ меняются по часам.

Запуск (build canon + RERUN-сравнение + health):
    .\\scripts\\run.ps1 scripts\\diag\\g9_l3_dataset_20261231.py
    .\\scripts\\run.ps1 scripts\\diag\\g9_l3_dataset_20261231.py --out .tmp\\g9-l3-rerun
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
for _p in ("src", "scripts", "scripts/diag"):
    if str(ROOT / _p) not in sys.path:
        sys.path.insert(0, str(ROOT / _p))

import g5_judge_20261230 as judger  # noqa: E402
import g7_dataset_20261230 as G7    # noqa: E402  (build_panel_daily, build_market_features)

# ---------------------------------------------------------------------------
# константы
# ---------------------------------------------------------------------------
G5_DIR = ROOT / "data" / "processed" / "datasets" / "g5-20261230"
G9_DIR = ROOT / "data" / "processed" / "datasets" / "g9-20261231"
RERUN_DIR = ROOT / ".tmp" / "g9-l3-rerun"
REPORT_STEM = ROOT / "reports" / "g9-l3-dataset-20261231"
LOG_DIR = ROOT / "logs" / "g9-l3"

VAL_END = pd.Timestamp("2025-04-23 23:59:59")
VAL_END_DAY = pd.Timestamp("2025-04-23").date()
N_OBS_EXPECTED = 1_197_705
N_FEATURES = 20
N_MARKET = 6        # imoex_ret_5d..breadth_5d (индекс-группа g7)

W52 = 252           # 52 недели торговых дней
EX_LOOKBACK = 10    # ex-флаг: скачок F_day в (D-10..D-1]
SEED = 20261230

# --- 20 фич (порядок = порядок колонок features.raw) ----------------------
_DAILY = ["mom_5d", "mom_20d", "mom_63d", "prev_ret", "dist_52w_hi", "dist_52w_lo",
          "std_5d", "std_20d", "vol_trend_5d", "log_turn_20d", "ex_10d_flag"]
_XS = ["xr_mom_5d", "xr_mom_20d", "xr_prev_ret"]
_MKT = ["imoex_ret_5d", "imoex_ret_20d", "imoex_vol_5d", "imoex_vol_20d",
        "breadth_d1", "breadth_5d"]
FEATURE_NAMES: list[str] = _DAILY + _XS + _MKT
_GROUPS = [("daily", _DAILY), ("cross", _XS), ("market", _MKT)]
GROUP_OF = {f: g for g, L in _GROUPS for f in L}
FEAT_IDX = {f: i for i, f in enumerate(FEATURE_NAMES)}
GROUP_SLICE = {g: [FEAT_IDX[f] for f in fl] for g, fl in _GROUPS}
ND, NX, NM = len(_DAILY), len(_XS), len(_MKT)
assert N_FEATURES == ND + NX + NM == 20
assert len(set(FEATURE_NAMES)) == 20


def git_sha() -> str:
    return subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                          capture_output=True, text=True,
                          cwd=str(ROOT)).stdout.strip()


def sha256_path(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


# ---------------------------------------------------------------------------
# per-name дневные фичи (as-of D-1) на дневных сериях g7
# ---------------------------------------------------------------------------

def per_name_daily_l3(pr: dict) -> dict:
    """col -> {day: np.array(ND)} — 11 дневных фич, индексированных днём имени."""
    per_close, per_turn, per_fday = G7.build_panel_daily(pr)
    out: dict[int, dict] = {}
    n = len(per_close)
    for col in range(n):
        d_close = per_close[col]
        ds = np.array(sorted(d_close), dtype="datetime64[D]")
        cs = np.array([d_close[dd] for dd in ds])
        ts = np.array([per_turn[col][dd] for dd in ds])
        fs = np.array([per_fday[col][dd] for dd in ds])
        m = len(ds)
        res: dict = {}
        for i, day in enumerate(ds):
            j = i - 1                      # pos последнего дня < day (as-of D-1)
            row = np.full(ND, np.nan)
            if j >= 0:
                c0 = cs[j]
                # моментум (позиции серии)
                if c0 > 0:
                    for k, idx in ((5, 0), (20, 1), (63, 2)):
                        if j >= k and np.isfinite(cs[j - k]) and cs[j - k] > 0:
                            row[idx] = c0 / cs[j - k] - 1.0
                # prev_ret
                if j >= 1 and c0 > 0 and np.isfinite(cs[j - 1]) and cs[j - 1] > 0:
                    row[3] = c0 / cs[j - 1] - 1.0
                # 52w экстремумы (окно кончается на j)
                lo = max(0, j - W52 + 1)
                w = cs[lo: j + 1]
                wf = w[np.isfinite(w)]
                if len(wf) and c0 > 0:
                    mx, mn = float(np.nanmax(wf)), float(np.nanmin(wf))
                    if mx > 0:
                        row[4] = c0 / mx - 1.0
                    if mn > 0:
                        row[5] = c0 / mn - 1.0
                # волатильность дневных ретов (ddof=1)
                row[6] = _dstd(cs, j, 5)
                row[7] = _dstd(cs, j, 20)
                # тренд оборота: t(D-1)/mean(t(D-6..D-2)) - 1 (как g7)
                t0 = ts[j]
                if j >= 1:
                    prev5 = ts[max(0, j - 5): j]
                    prev5f = prev5[np.isfinite(prev5)]
                    if np.isfinite(t0) and t0 > 0 and len(prev5f) and np.mean(prev5f) > 0:
                        row[8] = t0 / np.mean(prev5f) - 1.0
                # уровень оборота: log mean 20 дн.
                seg = ts[max(0, j - 19): j + 1]
                segf = seg[np.isfinite(seg)]
                if len(segf) and np.mean(segf) > 0:
                    row[9] = float(np.log(np.mean(segf)))
                # ex-флаг: скачок F_day в (D-10..D-1] по позициям
                lo2 = max(0, j - EX_LOOKBACK + 1)
                segf2 = fs[lo2: j + 1]
                if len(segf2) > 1:
                    jumps = np.abs(segf2[1:] / segf2[:-1] - 1.0)
                    row[10] = 1.0 if np.any(jumps[np.isfinite(jumps)] > 1e-9) else 0.0
            res[day] = row
        out[col] = res
    return out


def _dstd(cs: np.ndarray, j: int, k: int) -> float | np.floating:
    """Стд дневных ретов за k дней, кончающихся на j (as-of). nan если недостаточно."""
    if j - k < 0:
        return np.nan
    seg = cs[j - k: j + 1]
    if not (np.isfinite(seg).all() and np.all(seg > 0)):
        return np.nan
    r = seg[1:] / seg[:-1] - 1.0
    return float(np.std(r, ddof=1)) if len(r) > 1 else np.nan


# ---------------------------------------------------------------------------
# кросс-секционные ранги в [0, 1] внутри дня (as-of D-1)
# ---------------------------------------------------------------------------

def cross_rank(pr: dict, grid_dates: np.ndarray, daily: dict) -> np.ndarray:
    """(n_grid, n_names, 3) — xr_mom_5d/20d/prev_ret: rank(source)/(n-1)."""
    n_grid, n_names = len(grid_dates), len(pr["secids"])
    X = np.full((n_grid, n_names, NX), np.nan, dtype=np.float64)
    # for каждой grid-даты собрать пул конечных значений
    for g, gd in enumerate(grid_dates):
        pools: list[tuple[int, float, float, float]] = []
        for col in range(n_names):
            row = daily[col].get(gd)
            if row is None:
                continue
            v5, v20, pv = row[0], row[1], row[3]
            if np.isfinite(v5) and np.isfinite(v20) and np.isfinite(pv):
                pools.append((col, float(v5), float(v20), float(pv)))
        for axis in range(NX):
            vals = np.array([p[1 + axis] for p in pools], dtype=np.float64)
            if len(vals) < 2:
                continue
            order = vals.argsort()
            ranks = np.empty(len(vals), dtype=np.float64)
            ranks[order] = np.arange(len(vals))
            # средний ранг при связях не обязателен: ranks/(n-1) в [0,1]
            ranks = ranks / (len(vals) - 1)
            for p, r in zip(pools, ranks):
                X[g, p[0], axis] = r
    return X


# ---------------------------------------------------------------------------
# сборка
# ---------------------------------------------------------------------------

def assemble(out_dir: Path, pr: dict, *, log=print) -> dict:
    idx = pd.read_parquet(G5_DIR / "index.parquet")
    assert len(idx) == N_OBS_EXPECTED
    assert pd.Timestamp(idx["day"].max()) <= VAL_END, "g5 index пост-val_end"
    secids = list(pr["secids"])
    secid_col = {str(s): i for i, s in enumerate(secids)}
    n_names = len(secids)
    out_dir.mkdir(parents=True, exist_ok=True)

    grid_dates = np.array(sorted(set(pd.Timestamp(d).to_datetime64()
                                     for d in idx["day"].tolist())),
                          dtype="datetime64[D]")
    date_pos = {np.datetime64(d, "D"): i for i, d in enumerate(grid_dates)}

    M = np.asarray(G7.build_market_features(pr, grid_dates)[:, :N_MARKET], dtype=np.float64)
    daily = per_name_daily_l3(pr)
    XS = cross_rank(pr, grid_dates, daily)

    X = np.memmap(out_dir / "features.raw", dtype="float32", mode="w+",
                  shape=(len(idx), N_FEATURES))
    day_arr = idx["day"].to_numpy(dtype="datetime64[us]").astype("datetime64[D]")
    t0 = time.time()
    for i in range(len(idx)):
        col = secid_col[str(idx["secid"].iloc[i])]
        dp = date_pos[day_arr[i]]
        row = np.full(N_FEATURES, np.nan, dtype=np.float64)
        pnr = daily[col].get(day_arr[i])
        if pnr is not None:
            row[:ND] = pnr
        row[ND: ND + NX] = XS[dp, col, :]
        row[ND + NX:] = M[dp, :]
        X[i] = row.astype(np.float32, copy=False)
    X.flush()
    del X
    log(f"assembled {len(idx)} rows x {N_FEATURES} in {time.time() - t0:.0f}s")

    feat_docs = [{"name": f, "group": GROUP_OF[f]} for f in FEATURE_NAMES]
    (out_dir / "feature_names.json").write_text(
        json.dumps(feat_docs, ensure_ascii=False, indent=2), encoding="utf-8")

    fz = np.memmap(out_dir / "features.raw", dtype="float32", mode="r",
                   shape=(len(idx), N_FEATURES))
    Xall = np.asarray(fz[:, :])
    del fz
    nan_total = int(np.isnan(Xall).sum())
    nan_by_group = {g: int(np.isnan(Xall[:, GROUP_SLICE[g]]).sum()) for g, _ in _GROUPS}
    years = idx["day"].dt.year.to_numpy()
    nan_by_year = {int(y): int(np.isnan(Xall[years == y]).sum()) for y in np.unique(years)}
    per_feat = {}
    for f in FEATURE_NAMES:
        a = Xall[:, FEAT_IDX[f]]
        fin = a[np.isfinite(a)]
        per_feat[f] = {
            "n_nan": int(np.isnan(a).sum()),
            "nan_share": round(float(np.isnan(a).mean()), 6),
            "min": round(float(np.min(fin)), 6) if len(fin) else None,
            "median": round(float(np.median(fin)), 6) if len(fin) else None,
            "max": round(float(np.max(fin)), 6) if len(fin) else None,
        }
    del Xall

    sha_f = sha256_path(out_dir / "features.raw")
    manifest = {
        "dataset": "g9-20261231",
        "plan": "PLAN-20261230 L3 (daily scale; ADR-0078); pre-reg T-20261231-L3",
        "N_obs": int(len(idx)),
        "n_features": N_FEATURES,
        "n_features_by_group": {g: len(fl) for g, fl in _GROUPS},
        "val_end": str(VAL_END_DAY),
        "n_test": 0,
        "source": "canonical dividend-adjusted hourly panel -> daily series (ADR-0071); "
                  "market via g7 builder (IMOEX/EXTERNAL)",
        "git_sha": git_sha(),
        "seed": SEED,
        "files": {
            "features.raw": {"sha256": sha_f, "dtype": "float32",
                             "shape": list((len(idx), N_FEATURES))},
            "feature_names.json": {"sha256": sha256_path(out_dir / "feature_names.json")},
        },
        "payload_sha256": sha_f,
        "n_nan_total": nan_total,
        "n_nan_by_group": nan_by_group,
        "n_nan_by_year": nan_by_year,
        "per_feature": per_feat,
        "row_order": "g5-20261230/index.parquet (secid,day,hour) verbatim",
        "day_constancy": "features constant within (secid,day) by construction (health check)",
        "health": None,
    }
    return manifest, dict(elapsed=time.time() - t0)


def run_health(out_dir: Path, pr: dict) -> dict:
    idx = pd.read_parquet(G5_DIR / "index.parquet")
    fz = np.memmap(out_dir / "features.raw", dtype="float32", mode="r",
                   shape=(len(idx), N_FEATURES))
    X = np.asarray(fz[:, :])
    del fz
    day = idx["day"].dt.normalize().to_numpy()
    key = idx["secid"].astype(str) + "@" + day.astype(str)
    _, first = np.unique(key, return_index=True)
    const_viol = 0
    for g in range(len(first)):
        s, e = first[g], first[g + 1] if g + 1 < len(first) else len(idx)
        if e - s <= 1:
            continue
        seg = X[s:e, :]
        for c in range(N_FEATURES):
            col = seg[:, c]
            fin = col[np.isfinite(col)]
            if len(fin) > 1 and not np.all(fin == fin[0]):
                const_viol += 1
    n_groups = len(first)
    return {
        "day_constancy_violations": int(const_viol),
        "day_groups": int(n_groups),
        "day_constancy_pass": bool(const_viol == 0),
        "shape": list(X.shape),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None, help="каталог вывода (default: G9_DIR)")
    args, _ = ap.parse_known_args(argv)

    out_dir = ROOT / args.out if args.out else G9_DIR
    log_dir = LOG_DIR
    log_dir.mkdir(parents=True, exist_ok=True)
    REPORT_STEM.parent.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    pr = judger.provider()
    manifest, meta = assemble(out_dir, pr)
    health = run_health(out_dir, pr)
    if not health["day_constancy_pass"]:
        raise SystemExit(f"day-constancy FAIL: {health}")

    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    repo_sha = git_sha()
    REPORT_STEM.write_text(
        json.dumps({
            "dataset": manifest["dataset"], "git_sha": repo_sha,
            "payload_sha256": manifest["payload_sha256"],
            "n_obs": manifest["N_obs"], "n_features": manifest["n_features"],
            "n_nan_by_group": manifest["n_nan_by_group"],
            "day_constancy": health, "elapsed_s": round(time.time() - t0, 1),
            "notes": "daily-scale features; test/buffer not read (n_test=0, panel <= 2025-04-23)",
        }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "dataset": manifest["dataset"], "payload_sha256": manifest["payload_sha256"],
        "health": health, "gend_kb": manifest["N_obs"] * manifest["n_features"] * 4 // 1024,
        "canon_sha": repo_sha,
    }, ensure_ascii=False))

    # RERUN-сравнение (байтовый), если это канон
    if not args.out and RERUN_DIR.exists():
        shutil.rmtree(RERUN_DIR)
    if not args.out:
        mk = main(["--out", ".tmp/g9-l3-rerun"])
        rerun_dir = RERUN_DIR
        eq = dict(
            features=(out_dir / "features.raw").read_bytes()
                    == (rerun_dir / "features.raw").read_bytes(),
            names=(out_dir / "feature_names.json").read_bytes()
                  == (rerun_dir / "feature_names.json").read_bytes(),
            manifest=(out_dir / "manifest.json").read_bytes()
                     == (rerun_dir / "manifest.json").read_bytes(),
        )
        det = f"bytes_equal features/names/manifest: {eq}; " \
              f"payload_sha256 {manifest['payload_sha256'][:16]}"
        if not all(eq.values()):
            raise SystemExit(f"RERUN mismatch: {eq}")
        print(det + " -> RERUN PASS", flush=True)
        return 0
    print(f"(rerun) собрано в {out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
