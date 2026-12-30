"""G7 train/eval (PLAN-20261230 N3, spec ``N3-g7-features-spec-20261230.md``) — кросс-актив
и дневной масштаб: добавление g7-групп к g5 по одной (g5+index/global/basis/daily_mom) и все вместе.

Моды фич (--modes, через запятую):
  * g5  — контроль (только 51 фича g5-20261230); same-day, обязан воспроизвести N1 (допуск 2 %);
  * g7i — g5 + группа `index`     (IMOEX ret/vol + breadth)     из g7-20261230;
  * g7g — g5 + группа `global`    (внешние weeklies + vix_term);
  * g7b — g5 + группа `basis`     (FORTS-ролл SR/GZ/IMOEXF);
  * g7d — g5 + группа `daily_mom` (mom/moves/расстояние до 52W/тренд оборота/ex-флаг);
  * g7a — g5 + все 4 группы g7 (конкат).

Протокол обучения/оценки идемпотентен ``g6_train_eval_20261230.py`` (реюз модуля: G5T cvext folds,
OOF→(20087,153)→CS→.S.npz key G; судья v6 k=4/H=24/dec 0.65/floor −2 %/guards=1; per-year IC h8/h24/r_w,
эпохи, top-1). Гейт N3 (ориентир, план §N3): ΔIC h24 ≥ +0.01 И Δr_w ≥ +15 бп против same-day g5-контроля,
по всему OOF И по 2024–2025, ПО ГРУППАМ. Группа с Δ≤0 — снятие числами, не остановка.

Выброс/hints:
  * basis-группа: sber/gazp roll заполнен только у своих имён (~98 % NaN у других), imox — с 2023-11;
  * оценка 2025 = янв–апр (панель ≤ 2025-04-23, n_test=0, assert).

Запуск (полный прогон, CUDA):
    .\\scripts\\run.ps1 scripts\\diag\\g7_train_eval_20261230.py --modes g5,g7i,g7g,g7b,g7d,g7a \\
        --targets reg:trend_ret_8 --configs xgb_md6_lr03,xgb_md6_lr03_n800
    .\\scripts\\run.ps1 scripts\\diag\\g7_train_eval_20261230.py --eval-only
"""
from __future__ import annotations

import argparse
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

import g6_train_eval_20261230 as H6  # noqa: E402  (протокол/оценка/контроль N2)

SEED = H6.SEED
DT = np.float32

G5_DIR = H6.DATASET_DIR
G7_DIR = ROOT / "data/processed/datasets/g7-20261230"
SCORES_DIR = ROOT / "reports/_ver_n3_g7-scores"
CONTROL_REPORT = ROOT / "reports/g7-n3-control-20261230"
N3_REPORT = ROOT / "reports/g7-n3-20261230"

G7_GROUPS = ["index", "global", "basis", "daily_mom"]
MODE_GROUPS = {"g5": [], "g7i": ["index"], "g7g": ["global"], "g7b": ["basis"],
               "g7d": ["daily_mom"], "g7a": G7_GROUPS}
ALL_MODES = ["g5", "g7i", "g7g", "g7b", "g7d", "g7a"]
CONFIGS = H6.CONFIGS
EXPECTED_N1_N800 = H6.EXPECTED_N1_N800
TOL = H6.TOL
G5T_CHECK_SCORE = H6.G5T_CHECK_SCORE
MAX_PANEL_DAY = H6.MAX_PANEL_DAY


# ---------------------------------------------------------------------------
# данные: g5 (нашпилен через H6) + g7-группы
# ---------------------------------------------------------------------------

def _g7_names() -> list[dict]:
    raw = json.loads((G7_DIR / "feature_names.json").read_text("utf-8"))
    return [{"name": it["name"], "group": it.get("group")} for it in raw]


def load_g7_groups(g5_n_obs: int, groups: list[str]):
    """X7-колонки выбранных групп + их имена (memmap-чтение g7.raw)."""
    if not (G7_DIR / "features.raw").is_file():
        raise FileNotFoundError(
            f"g7-датасет ещё не собран: {G7_DIR}; сначала g7_dataset_20261230.py")
    names = _g7_names()
    n7 = int(json.loads((G7_DIR / "manifest.json").read_text("utf-8"))["n_features"])
    assert len(names) == n7 == 30
    X7 = np.memmap(G7_DIR / "features.raw", dtype=DT, mode="r",
                   shape=(g5_n_obs, n7))
    keep = [i for i, f in enumerate(names) if f["group"] in groups]
    assert keep, f"группы {groups} не дали ни одной g7-фичи"
    return np.asarray(X7[:, keep], dtype=DT), [names[i]["name"] for i in keep]


def build_data(mode: str) -> dict:
    data = H6.g5t().load_dataset()
    if mode == "g5":
        data = dict(data)
        data["mode"] = mode
        return data
    X5, names5 = H6.load_features("g5", int(data["n_obs"]))
    X7k, names7k = load_g7_groups(int(data["n_obs"]), MODE_GROUPS[mode])
    X = np.hstack([np.asarray(X5, dtype=DT), X7k])
    data = dict(data)
    data["X"] = X
    data["feature_names"] = names5 + names7k
    data["n_features"] = X.shape[1]
    data["mode"] = mode
    return data


# ---------------------------------------------------------------------------
# обучение (реюз H6) + сохранение скоров в N3-директорию
# ---------------------------------------------------------------------------

def train_score(data: dict, cfg_tag: str, axis: dict, device: str):
    return H6.train_score(data, cfg_tag, axis, device)


def save_score(mode: str, target: str, cfg_tag: str, G: np.ndarray,
               oof: np.ndarray, prov_extra: dict | None = None) -> Path:
    safe = f"{mode}_{target}_{cfg_tag}"
    path = SCORES_DIR / f"{safe}.S.npz"
    SCORES_DIR.mkdir(parents=True, exist_ok=True)
    prov = {"ticket": "T-20261230-N3", "mode": mode, "target": target,
            "config": cfg_tag, "seed": SEED,
            "cs_center": "G[s,c]=pred−nanmean(pred,row)",
            "oof_folds": "1..7 ext CV 2019..2025 (cvext)",
            "n_finite": int(np.isfinite(G).sum()),
            "oof_sha256": __import__("hashlib").sha256(
                np.asarray(oof, dtype=np.float64).tobytes()).hexdigest()[:16]}
    if prov_extra:
        prov.update(prov_extra)
    np.savez(path, G=np.asarray(G, dtype=np.float64),
             oof=np.asarray(oof, dtype=np.float64),
             provenance=json.dumps(prov, ensure_ascii=False))
    return path


# ---------------------------------------------------------------------------
# оценка + дельта к контролю g5
# ---------------------------------------------------------------------------

def _infer_meta(base: str) -> dict | None:
    for mode in ALL_MODES:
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


def ic_all(eval_row: dict, H: int) -> float | None:
    vals = [v["ic_mean"] for y, v in eval_row[f"ic{H}"].items()
            if v.get("ic_mean") is not None]
    return round(float(np.mean(vals)), 5) if vals else None


def _delta_rows(rows: dict, row_meta: dict) -> dict:
    """Δ против same-day g5-контроля для g7-мод (по target+config). Ключ — g7-мода."""
    delta = {}
    for name, r in rows.items():
        rm = row_meta.get(name, {})
        mode = rm.get("mode", "")
        if mode not in ("g7i", "g7g", "g7b", "g7d", "g7a"):
            continue
        target, cfg = rm.get("target", ""), rm.get("config", "")
        ctrl_name = f"g5_{target}_{cfg}"
        if ctrl_name not in rows:
            continue
        c = rows[ctrl_name]
        d = {
            "mode": mode, "target": target, "config": cfg,
            "group": None, "control": ctrl_name,
            "ic_h24_all": {"g5": ic_all(c, 24), "new": ic_all(r, 24)},
            "ic_h24_late": {"g5": c["epoch"]["late_2024_2025"]["ic_h24_mean"],
                            "new": r["epoch"]["late_2024_2025"]["ic_h24_mean"]},
            "r_w_all": {"g5": c["stats"]["r_w_bp"], "new": r["stats"]["r_w_bp"]},
            "r_w_late": {"g5": c["epoch"]["late_2024_2025"]["r_w_bp"],
                         "new": r["epoch"]["late_2024_2025"]["r_w_bp"]},
        }
        gia, gi_late = d["ic_h24_all"], d["ic_h24_late"]
        gw, gw_late = d["r_w_all"], d["r_w_late"]
        d["delta_ic_all"] = _s(gia["new"] is not None and gia["g5"] is not None and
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


# ---------------------------------------------------------------------------
# отчёты
# ---------------------------------------------------------------------------

def _jsonable(o):
    return H6._jsonable(o)


def _git_sha() -> str:
    return H6._git_sha()


def _nvidia() -> dict:
    return H6._nvidia()


def _tolerance_check(rows: dict) -> dict:
    return H6._tolerance_check(rows)


def write_control_report(rows: dict, runtime: dict, tol: dict) -> Path:
    out_json = CONTROL_REPORT.with_suffix(".json")
    md = CONTROL_REPORT.with_suffix(".md")
    chk = tol.get("n800", {})
    L = ["# G7 N3 — СМОК/контроль g5 (T-20261230-N3, harness end-to-end)",
         "",
         f"- Скрипт `scripts/diag/g7_train_eval_20261230.py` (реюз протокола/оценки "
         f"g6_train_eval_20261230) · git HEAD `{runtime.get('git_sha')}` · seed {SEED} · "
         f"GPU `{runtime.get('gpu0_after', {}).get('name')}` · n_test=0 · панель ≤ 2025-04-23 (assert).",
         "- Протокол idem `g5_target_train_20261230.py` (cvext folds 1..7, PIT train-медиана, "
         "OOF→(20087,153), CS-центрирование) · оценка idem `g6_n1_decay_20261230.py` "
         "(судья v6 rank k=4/H=24/dec 0.65/floor −2 %/guards=1).",
         "",
         "## 1. Смок g5-контроль (по-годовая, судья v6 n_test=0)",
         ""]
    for name in sorted(rows):
        L += H6._render_score_table(name, rows[name], None)
        L += ["---", ""]
    L += ["## 2. Сверка с N1-эталоном (trend_ret_8:xgb_md6_lr03_n800)",
          "",
          f"- Ожидание N1: mean {EXPECTED_N1_N800['mean']} %/мес · r_w "
          f"{EXPECTED_N1_N800['r_w']} бп · n {EXPECTED_N1_N800['n']} · T "
          f"{EXPECTED_N1_N800['T']} · по-годовые mean {EXPECTED_N1_N800['per_year_mean']}.",
          f"- Факт: {chk.get('actual', {}).get('mean')} | {chk.get('actual', {}).get('r_w')} | "
          f"{chk.get('actual', {}).get('n')} | {chk.get('actual', {}).get('T')} | "
          f"{chk.get('actual', {}).get('per_year_mean')}",
          f"- Расхождения: `{json.dumps(chk.get('diffs', {}), ensure_ascii=False)}`",
          f"- **Допуск 2 %: {'PASS' if chk.get('pass') else 'FAIL'}**",
          "",
          "## 3. Проверка eval-блока на готовом g5t-скоре (criterion 3)",
          f"- Скор `{G5T_CHECK_SCORE.relative_to(ROOT)}` → eval тем же блоком (ключ `g5t_check`).",
          "",
          "Воспроизведение:",
          "    .\\scripts\\run.ps1 scripts\\diag\\g7_train_eval_20261230.py --modes g5 --targets reg:trend_ret_8 --configs xgb_md6_lr03,xgb_md6_lr03_n800",
          ""]
    md.write_text("\n".join(L) + "\n", encoding="utf-8")
    out_json.write_text(
        json.dumps({"kind": "N3 control g5 (smoke)", "rows": rows,
                    "tol_n800": chk, "runtime": runtime},
                   ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    H6.write_csv(rows, CONTROL_REPORT.with_suffix(".csv"))
    return out_json


def write_n3_report(rows: dict, delta: dict, runtime: dict) -> Path:
    out_json = N3_REPORT.with_suffix(".json")
    md = N3_REPORT.with_suffix(".md")
    n_pass = sum(1 for d in delta.values() if d["gate"])
    L = ["# G7 N3 — кросс-актив и дневной масштаб: обучение+оценка (полный прогон)",
         "",
         "- Реюз протокола/оценки `g6_train_eval_20261230`; Δ против same-day g5-контроля "
         "по (target, config).",
         f"- Гейт N3 (ориентир): ΔIC h24 ≥ +0.01 И Δr_w ≥ +15 бп (по всему OOF И 2024–25) — "
         f"`{'PASS' if n_pass else '—'}` ({n_pass} из {len(delta)} g7-скоров). "
         f"Группа с Δ≤0 по ALL — снятие числами.",
         "",
         "## 1. По-годовая (mode target config)",
         ""]
    for name in sorted(rows):
        L += H6._render_score_table(name, rows[name], None)
        L += ["---", ""]
    L += ["## 2. Δ по группам против контроля g5",
          "",
          "| скор | группа | ΔIC ALL | ΔIC 24-25 | Δr_w ALL бп | Δr_w 24-25 бп | гейт |",
          "|---|---:|---:|---:|---:|---:|:---:|"]
    group_of_mode = {"g7i": "index", "g7g": "global", "g7b": "basis",
                     "g7d": "daily_mom", "g7a": "all"}
    for name, d in sorted(delta.items()):
        L.append(f"| {name} | {group_of_mode.get(d['mode'], d['mode'])} | "
                 f"{d['delta_ic_all']} | {d['delta_ic_late']} | "
                 f"{d['delta_rw_all']} | {d['delta_rw_late']} | "
                 f"{'✓' if d['gate'] else '✗'} |")
    # свернуть по группам: хотя бы 1 конфиг ≥ гейта
    by_group = {}
    for d in delta.values():
        g = group_of_mode.get(d["mode"], d["mode"])
        b = by_group.setdefault(g, {"n": 0, "n_pass": 0, "best_dic_all": None,
                                    "best_drw_all": None})
        b["n"] += 1
        if d["gate"]:
            b["n_pass"] += 1
        if b["best_dic_all"] is None or (d["delta_ic_all"] is not None and d["delta_ic_all"] > b["best_dic_all"]):
            b["best_dic_all"] = _s(d["delta_ic_all"])
        if b["best_drw_all"] is None or (d["delta_rw_all"] is not None and d["delta_rw_all"] > b["best_drw_all"]):
            b["best_drw_all"] = _s(d["delta_rw_all"])
    L += ["",
          "| группа | скоров | pass | лучший ΔIC ALL | лучший Δr_w ALL бп |",
          "|---|---|---:|---:|---:|"]
    for g in ["index", "global", "basis", "daily_mom", "all"]:
        b = by_group.get(g, {"n": 0, "n_pass": 0, "best_dic_all": None, "best_drw_all": None})
        L.append(f"| {g} | {b['n']} | {b['n_pass']} | {b['best_dic_all']} | {b['best_drw_all']} |")
    L += ["",
          "Подробно: `json` (полные числа, per-year каждой моды).",
          "",
          "## Аудит",
          f"- `{json.dumps(runtime.get('audit', {}), ensure_ascii=False)}`",
          ""]
    md.write_text("\n".join(L) + "\n", encoding="utf-8")
    out_json.write_text(
        json.dumps({"rows": rows, "delta": delta, "runtime": runtime},
                   ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    H6.write_csv(rows, N3_REPORT.with_suffix(".csv"))
    return out_json


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--modes", default=",".join(ALL_MODES),
                    help="моды фич через запятую: g5,g7i,g7g,g7b,g7d,g7a (default все)")
    ap.add_argument("--targets", default="reg:trend_ret_8",
                    help="таргеты kind:name (default reg:trend_ret_8)")
    ap.add_argument("--configs", default="xgb_md6_lr03,xgb_md6_lr03_n800",
                    help="конфиги через запятую")
    ap.add_argument("--eval-only", action="store_true",
                    help="только оценка сохранённых .S.npz (без обучения)")
    ap.add_argument("--check-g5t", action="store_true", default=True,
                    help="добавить готовый g5t-скор в таблицу оценки (criterion 3)")
    a = ap.parse_args(argv)

    modes = [m.strip() for m in a.modes.split(",") if m.strip()]
    targets = [t.strip() for t in a.targets.split(",") if t.strip()]
    cfg_tags = [c.strip() for c in a.configs.split(",") if c.strip()]

    for m in modes:
        if m not in ALL_MODES:
            raise SystemExit(f"неизвестная мода {m}; доступны {ALL_MODES}")
    for t in targets:
        if ":" in t and t.split(":", 1)[0] not in ("reg", "rank"):
            raise SystemExit(f"targets: kind должен быть reg или rank: {t}")
    for c in cfg_tags:
        if c not in CONFIGS:
            raise SystemExit(f"неизвестный конфиг {c}; доступны {sorted(CONFIGS)}")

    if not a.eval_only and not torch.cuda.is_available():
        raise SystemExit("require_cuda: CUDA недоступен — CPU-обучение запрещено (RULES §6)")
    H6.g5t().set_determinism()

    T0 = time.time()
    runtime: dict = {"gpu0_before": _nvidia(), "meta": {}}
    axes = [H6.axis_for(t) for t in targets]
    max_vram_mb = 0.0
    train_elapsed = 0.0

    if not a.eval_only:
        for mode in modes:
            data = build_data(mode)
            for axis in axes:
                for cfg_tag in cfg_tags:
                    tag = f"{mode}:{axis['name']}:{cfg_tag}"
                    t_f = time.time()
                    print(f"=== N3 train {tag} ...", flush=True)
                    G, oof, meta = train_score(data, cfg_tag, axis, "cuda:0")
                    path = save_score(mode, axis["name"], cfg_tag, G, oof,
                                      prov_extra={"train_meta": _jsonable(meta)})
                    torch.cuda.synchronize()
                    vram_mb = float(_nvidia().get("mem_used_mb", 0.0))
                    max_vram_mb = max(max_vram_mb, vram_mb)
                    torch.cuda.reset_peak_memory_stats()
                    dt = time.time() - t_f
                    train_elapsed += dt
                    runtime["meta"][tag] = {
                        "score_npz": str(path.relative_to(ROOT)),
                        "n_finite": int(np.isfinite(G).sum()),
                        "elapsed_s": round(dt, 1), "vram_mb_after": vram_mb,
                        "n_best": meta.get("n_best", {})}
                    print(f"... {tag}: n_finite {np.isfinite(G).sum()} · "
                          f"{dt:.1f} с · vram {vram_mb:.0f} МБ", flush=True)

    # --- оценка ---
    ctx = H6.EvalContext()
    panel_max = str(pd.Timestamp(max(pd.Timestamp(d) for d in ctx.panel.slot_day)).date())
    assert pd.Timestamp(panel_max) <= MAX_PANEL_DAY, f"панель > 2025-04-23: {panel_max}"

    rows: dict = {}
    row_meta: dict = {}
    score_paths: dict = {}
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
        print("!! нет скоров для оценки")
    for name, p in sorted(score_paths.items()):
        print(f"[eval] {name} ...", flush=True)
        rows[name] = ctx.evaluate(p)

    tol = {"n800": _tolerance_check(rows)}

    runtime["gpu0_after"] = _nvidia()
    runtime["total_elapsed_s"] = round(time.time() - T0, 1)
    runtime["train_elapsed_s"] = round(train_elapsed, 1)
    runtime["vram_peak_mb"] = round(max_vram_mb, 1)
    runtime["util_pct"] = runtime["gpu0_after"].get("util_pct")
    runtime["git_sha"] = _git_sha()
    runtime["audit"] = {
        "git_sha": runtime["git_sha"], "modes": modes, "targets": targets,
        "configs": cfg_tags, "n_test_read": 0, "panel_max_date": panel_max,
        "seed": SEED, "n_scores_evaluated": len(rows),
        "script_sha256": H6.hashlib.sha256(
            Path(__file__).resolve().read_bytes()).hexdigest()[:12],
    }

    write_control_report(rows, runtime, tol)
    print(f"control report: {CONTROL_REPORT.relative_to(ROOT)}.*  "
          f"tol_n800 PASS={tol['n800'].get('pass')}", flush=True)

    has_g7 = any(row_meta.get(n, {}).get("mode", "") in
                 ("g7i", "g7g", "g7b", "g7d", "g7a") for n in rows)
    if has_g7:
        delta = _delta_rows(rows, row_meta)
        write_n3_report(rows, delta, runtime)
        n_pass = sum(1 for d in delta.values() if d["gate"])
        print(f"g7 report: {N3_REPORT.relative_to(ROOT)}.*  gate N3 {n_pass}/{len(delta)}",
              flush=True)
    print(json.dumps({
        "elapsed_s": runtime["total_elapsed_s"], "vram_peak_mb": runtime["vram_peak_mb"],
        "tol_n800_pass": tol["n800"].get("pass"),
        "control_report": str(CONTROL_REPORT.relative_to(ROOT)),
        "g7_report": str(N3_REPORT.relative_to(ROOT)) if has_g7 else None,
    }, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
