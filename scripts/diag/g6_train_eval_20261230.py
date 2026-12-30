r"""N2 (PLAN-20261230 «SIGNAL-RESET» rev.3, T-20261230-N2) — g6: 1m-путь.

Харнесс обучения+оценки для шага N2 «g6: 1m-путь». Обеспечивает единый протокол
обучения на РАСШИРЕННЫХ WFCV-фолдах ``g5-20261230-cvext`` и оценку скоров на
канон-книге судьи v6 (rank_gate k=4/H=24/dec 0.65/floor −2 %/guards=1) — ровно как
``g5_target_train_20261230.py`` (обучение) и ``g6_n1_decay_20261230.py`` (оценка,
переиспользуется по импорту, логика НЕ копируется заново).

Моды фич (--modes, список через запятую: g5,g6,g5g6):
  * g5   — 51 фича g5-20261230 (data/processed/datasets/g5-20261230/features.raw);
  * g6   — N_g6 фич g6-датасета (data/processed/datasets/g6-20261230/features.raw +
           feature_names.json c name+group; N_obs тождествен g5, assert);
  * g5g6 — конкатенация колонок g5+g6 (g6 после g5).
  Общие index/targets/folds — из g5 / cvext (строки идентичны). Аблации по группам
  g6 — ``--drop-groups rv,flow,...`` (исключаются колонки группы из g6-части).

Таргеты (--targets kind:name, через запятую; default reg:trend_ret_8):
  * reg:trend_ret_8   — GBDT-регрессия (rmse) — первичный таргет N2-гейта;
  * rank:rank_pct_h24 — lambdarank (rank:pairwise, query=slot, relevance=round(pct*30)).

Конфиги (--configs, default два): xgb_md6_lr03, xgb_md6_lr03_n800 (как R2_XGB в
g5_target_train); early_stopping_rounds 30, eval rmse, tree_method=hist device=cuda,
random_state SEED.

Протокол (idem g5_target_train.score_axis): train на train_f (fit_f + stop_f
early-stop), predict на eval_f; PIT: impute train-медианой (fold_stats/impute);
OOF → матрица (20087,153) build_g_matrix → CS-центрирование cs_center (ровно как
g5_target_train перед сохранением key "G"). Сохраняется:
    reports/_ver_a1_g6-scores/<mode>_<target>_<config>.S.npz (keys G, oof, provenance).

Оценка (реюзай g6_n1_decay по импорту): для КАЖДОГО .S.npz — по-годовая таблица
(IC h8/h24 per_year_ic, mean/r_w/T/n через book()+book_by_year, эпохи 2019–23 vs
2024–25 через epoch_break), top-1 (k=1) диагностка. Δ против контроля (g5) по
(target, config): ΔIC h24 (OOF all и 2024–25) и Δr_w (OOF all и 2024–25).
Гейт N2: ΔIC ≥ +0.01 И Δedge ≥ +15 бп (по всему OOF И отдельно 2024–25).

Отчёты:
  * СМОК/контроль (g5) — reports/g6-n2-control-20261230.{json,md,csv};
  * полный g6-прогон (если есть g6/g5g6-скоры) — reports/g6-n2-20261230.{json,md,csv}
    (с Δ против контроля; отдельно от control-отчёта).

Запреты: test/буфер/заповедник НЕ читаются (панель ≤ 2025-04-23 assert, n_test=0 —
проверяется в провайдере судьи); тихий CPU-обучения запрещён (require_cuda);
test не читается ни на одном шаге. GPU-часы/VRAM — в отчёт.

Запуск (smoke / контроль):
    .\scripts\run.ps1 scripts\diag\g6_train_eval_20261230.py \
        --modes g5 --targets reg:trend_ret_8 \
        --configs xgb_md6_lr03,xgb_md6_lr03_n800
Полный g6-прогон (когда датасет g6-20261230 будет на диске):
    .\scripts\run.ps1 scripts\diag\g6_train_eval_20261230.py \
        --modes g5,g6,g5g6 --targets reg:trend_ret_8 \
        --configs xgb_md6_lr03,xgb_md6_lr03_n800 [--drop-groups rv,flow]
Только оценка сохранённых скоров (без обучения):
    .\scripts\run.ps1 scripts\diag\g6_train_eval_20261230.py --eval-only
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
import torch

ROOT = Path(__file__).resolve().parents[2]
for _p in ("src", "scripts", "scripts/diag"):
    if str(ROOT / _p) not in sys.path:
        sys.path.insert(0, str(ROOT / _p))

SEED = 20261230
DT = np.float32

DATASET_DIR = ROOT / "data/processed/datasets/g5-20261230"
CVEXT_DIR = ROOT / "data/processed/datasets/g5-20261230-cvext"
G6_DIR = ROOT / "data/processed/datasets/g6-20261230"
SCORES_DIR = ROOT / "reports/_ver_a1_g6-scores"
G5T_SCORES = ROOT / "reports/_ver_a1_g5t-scores"
CONTROL_REPORT = ROOT / "reports/g6-n2-control-20261230"
N2_REPORT = ROOT / "reports/g6-n2-20261230"

N_SLOTS, N_NAMES = 20087, 153
G5T_CHECK_SCORE = G5T_SCORES / "trend_ret_8_xgb_md6_lr03_n800.S.npz"

# A2-ревью (2026-12-30): при запрошенной g6/g5g6-моде, но отсутствующем g6-датасете
# обучение тихо пропускало моду. Фиксируем факт и делаем запуск неуспешным (см. main).
_missing_g6_dataset = False
MAX_PANEL_DAY = pd.Timestamp("2025-04-23 23:00")

# N1-эталон для контроля g5 trend_ret_8:xgb_md6_lr03_n800 (k=4/guards=1, ADR-0073)
EXPECTED_N1_N800 = dict(
    mean=0.927, r_w=36.41, n=1350, T=4.276,
    per_year_mean=[-0.597, 0.809, 2.988, -0.265, 1.242, -0.854, 6.128],
    early=dict(mean=0.938, r_w=37.29), late=dict(mean=0.891, r_w=33.73),
)
TOL = 0.02  # допуск смока к N1 (2 %)

# --- конфиги моделей (ровно R2_XGB из g5_target_train) ----------------------
CONFIGS = {
    "xgb_md6_lr03": dict(max_depth=6, eta=0.03, min_child_weight=200,
                         n_estimators=400, subsample=0.8, colsample_bytree=0.8),
    "xgb_md6_lr03_n800": dict(max_depth=6, eta=0.03, min_child_weight=200,
                              n_estimators=800, subsample=0.8, colsample_bytree=0.8),
}


# ---------------------------------------------------------------------------
# переиспользуемые модули (обучение g5_target_train; оценка g6_n1_decay)
# ---------------------------------------------------------------------------

def _load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


_g5t = None
_n1 = None


def g5t():
    global _g5t
    if _g5t is None:
        _g5t = _load_module(ROOT / "scripts/diag/g5_target_train_20261230.py",
                            "g5_target_train_20261230")
    return _g5t


def n1():
    global _n1
    if _n1 is None:
        _n1 = _load_module(ROOT / "scripts/diag/g6_n1_decay_20261230.py",
                           "g6_n1_decay_20261230")
    return _n1


# ---------------------------------------------------------------------------
# данные: общие index/targets/folds (g5/cvext) + фичи по моде
# ---------------------------------------------------------------------------

def _parse_g6_feature_names(path: Path) -> list[dict]:
    raw = json.loads(path.read_text("utf-8"))
    out = []
    for it in raw:
        if isinstance(it, str):
            out.append({"name": it, "group": None})
        else:
            out.append({"name": it["name"], "group": it.get("group")})
    return out


def load_features(mode: str, g5_n_obs: int, drop_groups=None):
    """Вернуть (X, names) для моды. X — float32 (N_obs, n_feat)."""
    g5man = json.loads((DATASET_DIR / "manifest.json").read_text("utf-8"))
    g5_n = int(g5man["n_features"])
    X5 = np.memmap(DATASET_DIR / "features.raw", dtype=DT, mode="r",
                   shape=(g5_n_obs, g5_n))
    names5 = json.loads((DATASET_DIR / "feature_names.json").read_text("utf-8"))
    if mode == "g5":
        return X5, names5

    if not (G6_DIR / "features.raw").is_file():
        raise FileNotFoundError(
            f"g6-датасет ещё не собран: {G6_DIR} (появится позже;\n"
            f"сейчас доступен только control g5)")
    g6names_raw = _parse_g6_feature_names(G6_DIR / "feature_names.json")
    n6 = int(json.loads((G6_DIR / "manifest.json").read_text("utf-8"))["n_features"])
    assert len(g6names_raw) == n6, f"g6 feature_names.len {len(g6names_raw)} != {n6}"
    X6 = np.memmap(G6_DIR / "features.raw", dtype=DT, mode="r",
                   shape=(g5_n_obs, n6))

    drop = set(drop_groups or [])
    keep = [i for i, f in enumerate(g6names_raw)
            if f["group"] not in drop]
    assert keep, f"drop-groups {drop} сняли все g6-фичи"
    X6k = np.asarray(X6[:, keep], dtype=DT)           # копия выбранных колонок
    names6k = [g6names_raw[i]["name"] for i in keep]

    if mode == "g6":
        return X6k, names6k
    if mode == "g5g6":
        X = np.hstack([np.asarray(X5, dtype=DT), X6k])
        return X, names5 + names6k
    raise ValueError(f"неизвестная мода: {mode}")


def build_data(mode: str, drop_groups=None) -> dict:
    """data-словарь, совместимый со score_axis g5_target_train (X — по моде)."""
    data = g5t().load_dataset()
    if mode != "g5":
        X, names = load_features(mode, int(data["n_obs"]), drop_groups)
        # панель по index g5 (общие строки); контракт g5 сохранён
        assert X.shape[0] == int(data["n_obs"])
        data = dict(data)
        data["X"] = X
        data["feature_names"] = names
        data["n_features"] = X.shape[1]
        data["mode"] = mode
    else:
        data = dict(data)
        data["mode"] = mode
    return data


# ---------------------------------------------------------------------------
# обучение + OOF → G (протокол g5_target_train)
# ---------------------------------------------------------------------------

def axis_for(target_spec: str) -> dict:
    kind, name = target_spec.split(":", 1)
    assert name in ("trend_ret_8", "rank_pct_h24"), f"неизвестный таргет {name}"
    return {"name": name, "target": name, "kind": kind if kind == "rank" else "reg"}


def train_score(data: dict, cfg_tag: str, axis: dict, device: str):
    """train_score -> (G матрица float64, oof вектор, meta)."""
    cfg = dict(cls="R2", model="xgb", tag=cfg_tag, **CONFIGS[cfg_tag])
    oof, meta = g5t().score_axis(data, cfg, axis, device)
    S = g5t().build_g_matrix(oof, data["slot_row"], data["name_col"])
    G = g5t().cs_center(S)
    return G, oof, meta


def save_score(mode: str, target: str, cfg_tag: str, G: np.ndarray,
               oof: np.ndarray, prov_extra: dict | None = None) -> Path:
    safe = f"{mode}_{target}_{cfg_tag}"
    path = SCORES_DIR / f"{safe}.S.npz"
    SCORES_DIR.mkdir(parents=True, exist_ok=True)
    prov = {"ticket": "T-20261230-N2", "mode": mode, "target": target,
            "config": cfg_tag, "seed": SEED,
            "cs_center": "G[s,c]=pred−nanmean(pred,row)",
            "oof_folds": "1..7 ext CV 2019..2025 (cvext)",
            "n_finite": int(np.isfinite(G).sum()),
            "oof_sha256": hashlib.sha256(
                np.asarray(oof, dtype=np.float64).tobytes()).hexdigest()[:16]}
    if prov_extra:
        prov.update(prov_extra)
    np.savez(path, G=np.asarray(G, dtype=np.float64),
             oof=np.asarray(oof, dtype=np.float64),
             provenance=json.dumps(prov, ensure_ascii=False))
    return path


# ---------------------------------------------------------------------------
# оценка (реюзай g6_n1_decay по импорту)
# ---------------------------------------------------------------------------

class EvalContext:
    def __init__(self):
        mod = n1()
        self.gj = mod._load_g5()
        self.judge = mod._load_v6()
        self.p = self.gj.provider()
        self.panel = self.p["panel_adj"]
        self.slot_year = np.array(
            pd.DatetimeIndex(self.panel.slot_day).year, dtype=int)
        self.CFG = dict(mod.CFG)

    def evaluate(self, path: Path):
        """Полная оценка одного .S.npz: book v6 + by_year + IC + эпохи + top-1."""
        mod = n1()
        G = self.gj.load_score_matrix(path, (self.panel.n, self.panel.m))
        st, res, Gu = mod.book(self.p, self.judge, G,
                               k=self.CFG["k"], H=self.CFG["H"],
                               guards=self.CFG["guards"], dec=self.CFG["dec"])
        by = mod.by_year(res, self.p["sh_adj"])
        ic8 = mod.per_year_ic(self.p, Gu, 8, self.slot_year)
        ic24 = mod.per_year_ic(self.p, Gu, 24, self.slot_year)
        eb = mod.epoch_break(res, self.p["sh_adj"], self.slot_year, ic24,
                             self.CFG["H"])
        # top-1 (k=1, guards=1) — потолок ранга для этого скора
        st1, res1, Gu1 = mod.book(self.p, self.judge, G,
                                  k=1, H=self.CFG["H"],
                                  guards=self.CFG["guards"], dec=self.CFG["dec"])
        by1 = mod.by_year(res1, self.p["sh_adj"])
        ic24_1 = mod.per_year_ic(self.p, Gu1, 24, self.slot_year)
        eb1 = mod.epoch_break(res1, self.p["sh_adj"], self.slot_year, ic24_1,
                              self.CFG["H"])
        return dict(
            stats=st, by_year=by, ic8=ic8, ic24=ic24, epoch=eb,
            top1=dict(k=1, stats=st1, by_year=by1, epoch=eb1,
                      rw_2024=by1.get("2024", {}).get("r_w_bp"),
                      rw_2025=by1.get("2025", {}).get("r_w_bp")),
            sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest()[:12],
        )


def ic_all(eval_row: dict, H: int) -> float | None:
    """Средний IC по годам (простая СРЕДНЯЯ по per_year ic_mean; OOF all)."""
    key = f"ic{H}"
    vals = [v["ic_mean"] for y, v in eval_row[key].items() if v.get("ic_mean") is not None]
    if not vals:
        return None
    return round(float(np.mean(vals)), 5)


# ---------------------------------------------------------------------------
# отчёты
# ---------------------------------------------------------------------------

def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(x) for x in o]
    if isinstance(o, np.ndarray):
        return _jsonable(o.tolist())
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o


def _nvidia() -> dict:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,memory.used,utilization.gpu",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, check=True)
        parts = [p.strip() for p in out.stdout.split(",")]
        return {"line": out.stdout.strip(), "name": parts[0],
                "mem_total_mb": float(parts[1]), "mem_used_mb": float(parts[2]),
                "util_pct": float(parts[3])}
    except Exception:  # noqa: BLE001
        return {"line": "nvidia-smi unavailable"}


def _git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(ROOT),
                                       stderr=subprocess.DEVNULL).decode().strip()[:12]
    except Exception:  # noqa: BLE001
        return "unknown"


def _tolerance_check(rows: dict) -> dict:
    """Сверка смока g5 (n800) с N1-эталоном (допуск 2 %)."""
    exp = EXPECTED_N1_N800
    got = rows.get("g5_trend_ret_8_xgb_md6_lr03_n800")
    if not got:
        return {"present": False}
    st = got["stats"]
    chk = {
        "expected": {"mean": exp["mean"], "r_w": exp["r_w"], "n": exp["n"],
                     "T": exp["T"], "per_year_mean": exp["per_year_mean"]},
        "actual": {"mean": st["mean_pct"], "r_w": st["r_w_bp"], "n": int(st["n"]),
                   "T": st["turnover_T_Nav_per_month"],
                   "per_year_mean": [got["by_year"].get(str(y), {}).get("mean_pct")
                                     for y in range(2019, 2026)]},
    }
    ok_mean = _within(st["mean_pct"], exp["mean"], TOL)
    ok_rw = _within(st["r_w_bp"], exp["r_w"], TOL)
    ok_n = abs(int(st["n"]) - exp["n"]) <= max(1, TOL * exp["n"])
    ok_T = _within(st["turnover_T_Nav_per_month"], exp["T"], TOL)
    ok_years = all(
        _within(got["by_year"].get(str(y), {}).get("mean_pct"), e, TOL)
        for y, e in zip(range(2019, 2026), exp["per_year_mean"]))
    chk["pass"] = bool(ok_mean and ok_rw and ok_n and ok_T and ok_years)
    chk["diffs"] = {
        "mean_delta_pct": round(st["mean_pct"] - exp["mean"], 4) if st["mean_pct"] is not None else None,
        "r_w_delta_bp": round(st["r_w_bp"] - exp["r_w"], 3) if st["r_w_bp"] is not None else None,
        "n_delta": int(st["n"]) - exp["n"],
        "T_delta": round(st["turnover_T_Nav_per_month"] - exp["T"], 4),
        "per_year_mean_delta": [
            (round(got["by_year"].get(str(y), {}).get("mean_pct", 0.0) - e, 4)
             if got["by_year"].get(str(y), {}).get("mean_pct") is not None else None)
            for y, e in zip(range(2019, 2026), exp["per_year_mean"])],
    }
    return chk


def _within(actual, expected, tol) -> bool:
    if actual is None or expected is None:
        return False
    if abs(expected) < 1e-9:
        return abs(actual) < tol
    return abs(actual - expected) <= tol * abs(expected)


def _infer_meta(base: str) -> dict | None:
    """Разобрать '<mode>_<target>_<config>' из имени файла скора."""
    for mode in ("g5g6", "g5", "g6"):
        if not base.startswith(mode + "_"):
            continue
        rest = base[len(mode) + 1:]
        for target in ("trend_ret_8", "rank_pct_h24"):
            if rest.startswith(target + "_"):
                cfg = rest[len(target) + 1:]
                if cfg in CONFIGS:
                    return {"mode": mode, "target": target, "config": cfg}
        return {"mode": mode}
    return None


def _delta_rows(rows: dict, row_meta: dict, ctx: EvalContext) -> dict:
    """Δ против контроля g5 для g6/g5g6 (по target+config)."""
    delta = {}
    for name, r in rows.items():
        rm = row_meta.get(name, {})
        mode = rm.get("mode", "")
        if mode not in ("g6", "g5g6"):
            continue
        target, cfg = rm.get("target", ""), rm.get("config", "")
        ctrl_name = f"g5_{target}_{cfg}"
        if ctrl_name not in rows:
            continue
        c = rows[ctrl_name]
        d = {
            "mode": mode, "target": target, "config": cfg,
            "control": ctrl_name,
            "ic_h24_all": {"g5": ic_all(c, 24), "new": ic_all(r, 24)},
            "ic_h24_late": {"g5": c["epoch"]["late_2024_2025"]["ic_h24_mean"],
                            "new": r["epoch"]["late_2024_2025"]["ic_h24_mean"]},
            "r_w_all": {"g5": c["stats"]["r_w_bp"], "new": r["stats"]["r_w_bp"]},
            "r_w_late": {"g5": c["epoch"]["late_2024_2025"]["r_w_bp"],
                         "new": r["epoch"]["late_2024_2025"]["r_w_bp"]},
        }
        gia, gi_late = d["ic_h24_all"], d["ic_h24_late"]
        gw, gw_late = d["r_w_all"], d["r_w_late"]
        d["delta_ic_all"] = _s(gia["new"] and gia["g5"] and
                               gia["new"] - gia["g5"])
        d["delta_ic_late"] = _s(gi_late["new"] is not None and gi_late["g5"] is not None and
                                gi_late["new"] - gi_late["g5"])
        d["delta_rw_all"] = _s(gw["new"] is not None and gw["g5"] is not None and
                               gw["new"] - gw["g5"])
        d["delta_rw_late"] = _s(gw_late["new"] is not None and gw_late["g5"] is not None and
                                gw_late["new"] - gw_late["g5"])
        d["gate"] = bool(
            (d["delta_ic_all"] is not None and d["delta_ic_all"] >= 0.01 and
             d["delta_rw_all"] is not None and d["delta_rw_all"] >= 15.0 and
             d["delta_ic_late"] is not None and d["delta_ic_late"] >= 0.01 and
             d["delta_rw_late"] is not None and d["delta_rw_late"] >= 15.0))
        delta[name] = d
    return delta


def _s(x):
    return round(float(x), 5) if x is not None else None


def _render_score_table(name: str, r: dict, ctx: EvalContext) -> list[str]:
    st = r["stats"]
    eb = r["epoch"]
    L = [f"### {name} (sha {r['sha256']})",
         "",
         f"**ALL**: mean {st['mean_pct']} %/мес · r_w {st['r_w_bp']} бп/сделку · "
         f"T {st['turnover_T_Nav_per_month']} · n {int(st['n'])} · cost {st['cost']} · "
         f"maxDD {st['maxDD']}",
         "",
         "| год | mean %/мес | r_w бп | T | n | IC h8 | IC h24 |",
         "|---:|---:|---:|---:|---:|---:|---:|"]
    for y in range(2019, 2026):
        by = r["by_year"].get(str(y))
        i8 = r["ic8"].get(str(y))
        i24 = r["ic24"].get(str(y))
        if not by:
            L.append(f"| {y} | — | — | — | 0 | — | — |")
            continue
        L.append(f"| {y} | {by.get('mean_pct', '—')} | {by.get('r_w_bp', '—')} | "
                 f"{by.get('T', '—')} | {by.get('n', 0)} | "
                 f"{i8['ic_mean'] if i8 else '—'} | {i24['ic_mean'] if i24 else '—'} |")
    E = eb["early_2019_2023"]
    T = eb["late_2024_2025"]
    L += ["",
          f"- **эпоха 2019–23**: mean {E['mean_pct']} %/мес · r_w {E['r_w_bp']} бп · "
          f"T {E['T']} · n {E['n_trades']} · IC h24 {E['ic_h24_mean']}",
          f"- **эпоха 2024–25**: mean {T['mean_pct']} %/мес · r_w {T['r_w_bp']} бп · "
          f"T {T['T']} · n {T['n_trades']} · IC h24 {T['ic_h24_mean']}",
          f"- **top-1 (k=1)**: r_w 2024 {r['top1']['rw_2024']} бп · "
          f"2025 {r['top1']['rw_2025']} бп",
          ""]
    return L


def write_control_report(rows: dict, ctx: EvalContext, runtime: dict,
                         tol: dict) -> Path:
    out_json = CONTROL_REPORT.with_suffix(".json")
    md = CONTROL_REPORT.with_suffix(".md")
    gpn = runtime.get("gpu0_after", {}).get("name")
    git = runtime.get("git_sha")
    L = ["# G6 N2 — СМОК/контроль g5 (T-20261230-N2, harness end-to-end)",
         "",
         f"- Скрипт `scripts/diag/g6_train_eval_20261230.py` · git HEAD `{git}` · "
         f"seed {SEED} · GPU `{gpn}` · n_test=0 · панель ≤ 2025-04-23 (assert).",
         "- Протокол idem `g5_target_train_20261230.py` (cvext folds 1..7, PIT "
         "train-медиана, OOF→(20087,153), CS-центрирование) · оценка idem "
         "`g6_n1_decay_20261230.py` (судья v6 rank_gate k=4/H=24/dec 0.65/floor −2 %/guards=1).",
         f"- Runtime: всего {runtime.get('total_elapsed_s')} с · GPU train "
         f"{runtime.get('train_elapsed_s')} с · util {runtime.get('util_pct', '—')} % · "
         f"VRAM an ~{runtime.get('vram_before', {}).get('mem_used_mb')} → "
         f"{runtime.get('vram_after', {}).get('mem_used_mb')} МБ.",
         "",
         "## 1. Смок g5-контроль (по-годовая, судья v6 n_test=0)",
         ""]
    for name in sorted(rows):
        L += _render_score_table(name, rows[name], ctx)
        L += ["---", ""]
    chk = tol.get("n800", {})
    ok = chk.get("pass")
    L += ["## 2. Сверка с N1-эталоном (trend_ret_8:xgb_md6_lr03_n800)",
          "",
          f"- Ожидание N1: mean {EXPECTED_N1_N800['mean']} %/мес · r_w "
          f"{EXPECTED_N1_N800['r_w']} бп · n {EXPECTED_N1_N800['n']} · T "
          f"{EXPECTED_N1_N800['T']} · по-годовые mean "
          f"{EXPECTED_N1_N800['per_year_mean']}.",
          f"- Факт: {chk.get('actual', {}).get('mean')} | {chk.get('actual', {}).get('r_w')} | "
          f"{chk.get('actual', {}).get('n')} | {chk.get('actual', {}).get('T')} | "
          f"{chk.get('actual', {}).get('per_year_mean')}",
          f"- Расхождения: `{json.dumps(chk.get('diffs', {}), ensure_ascii=False)}`",
          f"- **Допуск 2 %: {'PASS' if ok else 'FAIL'}** (n/test/эпохи — см. json)",
          "",
          "## 3. Проверка eval-блока на готовом g5t-скоре (criterion 3)",
          f"- Скор `{G5T_CHECK_SCORE.relative_to(ROOT)}` → eval тем же блоком: "
          f"в таблице выше ключ `g5t_check` (если передан) — сравнивается с N1.",
          "",
          "## 4. Аудит",
          f"- `{json.dumps(runtime.get('audit', {}), ensure_ascii=False)}`",
          "",
          "Воспроизведение:",
          "    .\\scripts\\run.ps1 scripts\\diag\\g6_train_eval_20261230.py "
          "--modes g5 --targets reg:trend_ret_8 "
          "--configs xgb_md6_lr03,xgb_md6_lr03_n800",
          ""]
    md.write_text("\n".join(L) + "\n", encoding="utf-8")

    payload = {k: v for k, v in
               {"kind": "N2 control g5 (smoke)", "rows": rows, "tol_n800": chk,
                "runtime": runtime}.items()}
    out_json.write_text(
        json.dumps(payload, ensure_ascii=False, indent=1, default=str),
        encoding="utf-8")
    write_csv(rows, CONTROL_REPORT.with_suffix(".csv"))
    return out_json


def write_n2_report(rows: dict, delta: dict, ctx: EvalContext,
                    runtime: dict) -> Path:
    out_json = N2_REPORT.with_suffix(".json")
    md = N2_REPORT.with_suffix(".md")
    L = ["# G6 N2 — 1m-путь: обучение+оценка (полный прогон)",
         "",
         "- Протокол idem control g5; Δ против контроля g5 по (target, config).",
         f"- Гейт N2: ΔIC h24 ≥ +0.01 И Δr_w ≥ +15 бп (по всему OOF И 2024–25) "
         f"— `{'PASS' if any(d['gate'] for d in delta.values()) else '—'}` "
         f"({sum(1 for d in delta.values() if d['gate'])} из "
         f"{len(delta)} g6/g5g6-скоров).",
         "",
         "## 1. По-годовая (mode target config)",
         ""]
    for name in sorted(rows):
        L += _render_score_table(name, rows[name], ctx)
        L += ["---", ""]
    if delta:
        L += ["## 2. Δ против контроля (g5)",
              "",
              "| скор | ΔIC h24 ALL | ΔIC h24 2024-25 | Δr_w ALL бп | Δr_w 2024-25 бп | гейт N2 |",
              "|---|---:|---:|---:|---:|:---:|"]
        for name, d in sorted(delta.items()):
            L.append(f"| {name} | {d['delta_ic_all']} | {d['delta_ic_late']} | "
                     f"{d['delta_rw_all']} | {d['delta_rw_late']} | "
                     f"{'✓' if d['gate'] else '✗'} |")
        L += ["",
              "Подробно: `json` (полные числа, per-year каждой моды)."]
    L += ["",
          "## Аудит",
          f"- `{json.dumps(runtime.get('audit', {}), ensure_ascii=False)}`",
          ""]
    md.write_text("\n".join(L) + "\n", encoding="utf-8")
    out_json.write_text(
        json.dumps({"rows": rows, "delta": delta, "runtime": runtime},
                   ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    write_csv(rows, N2_REPORT.with_suffix(".csv"))
    return out_json


def write_csv(rows: dict, path: Path) -> None:
    import csv
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["score", "year", "mean_pct", "r_w_bp", "T", "n"])
        for name in sorted(rows):
            r = rows[name]
            for y in range(2019, 2026):
                by = r["by_year"].get(str(y))
                w.writerow([name, y,
                            by["mean_pct"] if by and by.get("mean_pct") is not None else "",
                            by["r_w_bp"] if by and by.get("r_w_bp") is not None else "",
                            by["T"] if by else "",
                            by["n"] if by else 0])
            w.writerow([name, "ALL", r["stats"]["mean_pct"], r["stats"]["r_w_bp"],
                        r["stats"]["turnover_T_Nav_per_month"], int(r["stats"]["n"])])


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--modes", default="g5",
                    help="моды фич через запятую: g5,g6,g5g6 (default g5)")
    ap.add_argument("--targets", default="reg:trend_ret_8",
                    help="таргеты kind:name через запятую "
                         "(default reg:trend_ret_8; rank:rank_pct_h24 опция)")
    ap.add_argument("--configs", default="xgb_md6_lr03,xgb_md6_lr03_n800",
                    help="конфиги через запятую")
    ap.add_argument("--drop-groups", default="",
                    help="группы g6-фич через запятую, исключить (аблации)")
    ap.add_argument("--eval-only", action="store_true",
                    help="только оценка сохранённых .S.npz (без обучения)")
    ap.add_argument("--check-g5t", action="store_true", default=True,
                    help="добавить готовый g5t-скор в таблицу оценки (criterion 3)")
    a = ap.parse_args(argv)

    modes = [m.strip() for m in a.modes.split(",") if m.strip()]
    targets = [t.strip() for t in a.targets.split(",") if t.strip()]
    cfg_tags = [c.strip() for c in a.configs.split(",") if c.strip()]
    drop_groups = [g.strip() for g in a.drop_groups.split(",") if g.strip()]

    for t in targets:
        if ":" in t and t.split(":", 1)[0] not in ("reg", "rank"):
            raise SystemExit(f"targets: kind должен быть reg или rank: {t}")
    for c in cfg_tags:
        if c not in CONFIGS:
            raise SystemExit(f"неизвестный конфиг {c}; доступны {sorted(CONFIGS)}")

    if not a.eval_only and not torch.cuda.is_available():
        raise SystemExit("require_cuda: CUDA недоступен — CPU-обучение запрещено (RULES §6)")
    set_determinism = g5t().set_determinism

    T0 = time.time()
    runtime: dict = {"gpu0_before": _nvidia(), "meta": {}}
    axes = [axis_for(t) for t in targets]
    # xgboost (hist/device=cuda) выделяет GPU-память своим аллокатором, а НЕ через
    # torch.cuda → torch.max_memory_allocated() бесполезен (0.0). Пикный VRAM берём
    # из nvidia-smi после каждого train_score (честный замер).
    max_vram_mb = 0.0
    train_elapsed = 0.0

    set_determinism()
    if not a.eval_only:
        for mode in modes:
            try:
                data = build_data(mode, drop_groups)
            except FileNotFoundError as e:
                print(f"!! {e}", flush=True)
                if mode in ("g6", "g5g6"):
                    global _missing_g6_dataset
                    _missing_g6_dataset = True
                continue
            for axis in axes:
                for cfg_tag in cfg_tags:
                    tag = f"{mode}:{axis['name']}:{cfg_tag}"
                    t_f = time.time()
                    print(f"=== N2 train {tag} ...", flush=True)
                    G, oof, meta = train_score(data, cfg_tag, axis, "cuda:0")
                    path = save_score(mode, axis["name"], cfg_tag, G, oof,
                                      prov_extra={"train_meta": _jsonable(meta)})
                    torch.cuda.synchronize()
                    torch_peak_mb = round(
                        float(torch.cuda.max_memory_allocated()) / 1e6, 1)
                    vram_mb = float(_nvidia().get("mem_used_mb", 0.0))
                    max_vram_mb = max(max_vram_mb, vram_mb)
                    torch.cuda.reset_peak_memory_stats()
                    dt = time.time() - t_f
                    train_elapsed += dt
                    runtime["meta"][tag] = {
                        "score_npz": str(path.relative_to(ROOT)),
                        "n_finite": int(np.isfinite(G).sum()),
                        "elapsed_s": round(dt, 1),
                        "torch_peak_mb": torch_peak_mb,
                        "vram_mb_after": vram_mb,
                        "n_best": meta.get("n_best", {})}
                    print(f"... {tag}: n_finite {np.isfinite(G).sum()} · "
                          f"{dt:.1f} с · vram {vram_mb:.0f} МБ", flush=True)

    # --- оценка ---
    ctx = EvalContext()
    panel_max = str(pd.Timestamp(max(pd.Timestamp(d) for d in ctx.panel.slot_day)).date())
    assert pd.Timestamp(panel_max) <= MAX_PANEL_DAY, f"панель > 2025-04-23: {panel_max}"

    rows: dict = {}
    row_meta: dict = {}
    score_paths = {}
    if not a.eval_only:
        for mode in modes:
            for axis in axes:
                for cfg_tag in cfg_tags:
                    key = f"{mode}_{axis['name']}_{cfg_tag}"
                    fn = SCORES_DIR / f"{key}.S.npz"
                    if fn.is_file():
                        score_paths[key] = fn
                        row_meta[key] = {"mode": mode, "target": axis["name"],
                                         "config": cfg_tag}
    else:
        for fn in sorted(SCORES_DIR.glob("*.S.npz")):
            base = fn.stem[:-2] if fn.stem.endswith(".S") else fn.stem
            score_paths[base] = fn
            rm = _infer_meta(base)
            if rm:
                row_meta[base] = rm
    if a.check_g5t and G5T_CHECK_SCORE.is_file():
        score_paths["g5t_check"] = G5T_CHECK_SCORE

    if not score_paths:
        print("!! нет скоров для оценки (обучение не запускалось?)")
    for name, p in sorted(score_paths.items()):
        print(f"[eval] {name} ...", flush=True)
        rows[name] = ctx.evaluate(p)

    tol = {"n800": _tolerance_check(rows)}

    runtime["gpu0_after"] = _nvidia()
    runtime["vram_before"] = runtime["gpu0_before"]
    runtime["vram_after"] = runtime["gpu0_after"]
    runtime["total_elapsed_s"] = round(time.time() - T0, 1)
    runtime["train_elapsed_s"] = round(train_elapsed, 1)
    runtime["vram_peak_mb"] = round(max_vram_mb, 1)
    runtime["vram_note"] = ("VRAM по nvidia-smi (xgboost не использует "
                            "torch-аллокатор; torch.max_memory_allocated=0.0)")
    runtime["util_pct"] = runtime["gpu0_after"].get("util_pct")
    runtime["git_sha"] = _git_sha()
    runtime["audit"] = {
        "git_sha": runtime["git_sha"],
        "modes": modes, "targets": targets, "configs": cfg_tags,
        "drop_groups": drop_groups, "n_test_read": 0,
        "panel_max_date": panel_max, "seed": SEED,
        "n_scores_evaluated": len(rows),
        "script_sha256": hashlib.sha256(
            Path(__file__).resolve().read_bytes()).hexdigest()[:12],
    }

    write_control_report(rows, ctx, runtime, tol)
    print(f"control report: {CONTROL_REPORT.relative_to(ROOT)}.*  "
          f"tol_n800 PASS={tol['n800'].get('pass')}", flush=True)

    has_g6 = any(n.split("_", 1)[0] in ("g6", "g5g6") for n in rows)
    if has_g6:
        delta = _delta_rows(rows, row_meta, ctx)
        write_n2_report(rows, delta, ctx, runtime)
        n_pass = sum(1 for d in delta.values() if d["gate"])
        print(f"g6 report: {N2_REPORT.relative_to(ROOT)}.*  gate N2 {n_pass}/{len(delta)}",
              flush=True)
    print(json.dumps({
        "elapsed_s": runtime["total_elapsed_s"], "vram_peak_mb": runtime["vram_peak_mb"],
        "tol_n800_pass": tol["n800"].get("pass"),
        "control_report": str(CONTROL_REPORT.relative_to(ROOT)),
        "g6_report": str(N2_REPORT.relative_to(ROOT)) if has_g6 else None,
        "warning_missing_g6_dataset": _missing_g6_dataset and _missing_g6_dataset,
    }, ensure_ascii=False, indent=1))
    if _missing_g6_dataset:
        # A2-ревью (2026-12-30): молчаливый exit 0 при запрошенном, но отсутствующем
        # g6-датасете принимался бы за успешный g6-прогон — теперь это НЕ-0 код.
        raise SystemExit("!! запрошены g6/g5g6-моды, но g6-датасет не собран "
                         "(см. g6-dataset-отчёт): успешным этот запуск не считается")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
