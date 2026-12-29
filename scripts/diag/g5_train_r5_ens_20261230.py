r"""G5 (PLAN-20261229 rev.4 §5, ADR-0071, T-20261230-G5) — класс R5 ансамбль.

Парад моделей — **класс R5 (ансамбль), финальный для G5** на замороженном
dividend-adjusted датасете ``g5-20261230`` (payload ``c0669c94…``). Существует ли
композиция существующих OOF-скоров легов R1–R4 (без переобучения), у которой
канон-книга judge v5 (``risk_cap_nav=True``) даёт ворота **``r_w ≥ 50 бп ∧ mean > 0``**,
устойчиво OOF, **≥5/7 лет mean>0**?  Пре-рег (TRIALS T-20261230-G5, §R5): вес
{равный, парный-корр}, 1 сид = **2 конфига**.  R5 = последний класс парада: если
FAIL — терминальная FAIL-ветвь плана (честный FAIL с числом + полная сводка парада).

ИСТОЧНИКИ (готовые OOF-скоры, все VER-PASS, same-day, детерминированы; НЕ переобучаем):
* R1+R2: ``reports/g5-r1r2-20261230-scores/{r1_ridge_a10,r1_ridge_a1,r1_el_09,
  r1_el_05,xgb_md6_lr03,xgb_md4_lr05}.S.npz``  (6 легов);
* R3 MLP: ``reports/g5-r3-mlp-20261230-scores/mlp_h{128,256}_e{4,6}.S.npz`` (4 лега);
* R4 seq: ``reports/g5-r4-seq-20261230-scores/seq_{lstm,gru}.S.npz`` (2 лега).
Каждый npz: key ``G`` = (20087, 153), уже CS-центрирован, n_finite_oof 666 379.

ЗАФИКСИРОВАНО ДО ЧИСЛА КНИГИ (пул, нормировка, формула весов — не подгоняем под OOF-книгу):
* **Пул — все 12 легов** (без ручного отбора, без «лучшего по классу» — исключает
  селекционное смещение; короткий выбор = cherry-picking, запрещено).
* **Нормировка (фикс., OOF-консистентная):** z-score каждого лега по объединённому
  OOF-региону (common конечные ячейки 666 379): ``z_i = (x_i − μ_i)/σ_i``, где μ_i/σ_i —
  mean/std предсказаний лега на OOF-регионе (только предсказания; val/test/таргет не
  используются).  БЕЗ нормировки «равный» пул был бы доминирован семьёй MLP (σ ~0.021
  против σ ~0.0034 у GBDT — в ~8 раз), т.е. не был бы «равным».
* **ens_equal:** ``w_i = 1/12``, ``E = mean_{i∈S} z_i`` по конечным (cover сохранён).
* **ens_parcorr:** ``ρ_{ij}`` — Pearson-корр ``z_i ↔ z_j`` по OOF-региону;
  ``ρ̄_i = mean_{j≠i} ρ_{ij}`` (средняя попарная корреляция лега с остальными);
  ``w'_i = max(0, 1 − ρ̄_i)``; если ``Σw' = 0`` (все корреляции = 1) → ``w_i = 1/12``;
  иначе ``w_i = w'_i / Σ w'``; ``E = (Σ_{i∈S} w_i z_i)/(Σ_{i∈S} w_i)`` по конечным.
  Идея: легам, сильно коррелирующим с толпой, даём меньший вес (избыточность),
  декоррелированным — больший (диверсификация).  Формула фиксирована и считается только
  по предсказаниям на OOF-регионе, до запуска книги.
* **Композиция NaN (оба конфига):** в ячейке с конечным подмножеством S легов —
  среднее/взвешенное по S (cover сохранён); где легов нет — NaN.
* **Выход:** восстановление (20087, 153), **CS-центрирование** (``cs_center`` канона).
  Оба конфига проходят ``g5_judge_20261230.py`` (score=|G|, sides=sign(G), q85-гейт,
  маска G3, shortable 73) — канон-книга judge v5 `risk_cap_nav=True`.

Ворота T-20261230-G5 (R5 = финал парада): ``r_w ≥ 50 бп ∧ mean > 0 ∧ ≥5/7 лет``
(OOF, adjusted, судья).  PASS → кандидат → G6; FAIL → терминальная FAIL-ветвь:
честный FAIL с числом + полная таблица парада R1–R5 (данные — judge-отчёты легов
``reports/g5-judge-<leg>-20261230.json``, общий харнесс).

Запреты: ``test``/буфер/заповедник НЕ читаются (панель ≤ 2025-04-23 assert);
val не используется (веса — только OOF-предсказания); в ``data/processed/datasets``
НЕ пишем; тихий CPU-обучения неприменим (R5 — композиция, GPU не обязателен);
seed 20261230 фиксирован.  Композиция — CPU (это не «обучение», RULES §6 о CPU не
ограничивает статистическую композицию готовых скоров).

Запуск (реально, без коммита — коммитит оркестратор):
    .\scripts\run.ps1 scripts\diag\g5_train_r5_ens_20261230.py
"""
from __future__ import annotations

import argparse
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

from g5_train_r1r2_20261230 import (          # noqa: E402  (канон R1/R2/R3/R4)
    load_dataset,
    build_g_matrix,
    cs_center,
    nvidia_smi,
    git_sha,
    N_SLOTS,
    N_NAMES,
)

SEED = 20261230                                # фиксированный (без RNG в композиции)
DT = np.float64

# --- пул легов (зафиксирован ДО чисел книги) ----------------------------------
LEG_DIRS = {
    "R1R2": "reports/g5-r1r2-20261230-scores",
    "R3": "reports/g5-r3-mlp-20261230-scores",
    "R4": "reports/g5-r4-seq-20261230-scores",
}
POOL = [
    # (tag, класс-семья, путь)
    ("r1_ridge_a10", "R1"),
    ("r1_ridge_a1", "R1"),
    ("r1_el_09", "R1"),
    ("r1_el_05", "R1"),
    ("xgb_md6_lr03", "R2"),
    ("xgb_md4_lr05", "R2"),
    ("mlp_h128_e4", "R3"),
    ("mlp_h128_e6", "R3"),
    ("mlp_h256_e4", "R3"),
    ("mlp_h256_e6", "R3"),
    ("seq_lstm", "R4"),
    ("seq_gru", "R4"),
]
LEG_DIR_BY_TAG = {
    "r1_ridge_a10": "R1R2", "r1_ridge_a1": "R1R2", "r1_el_09": "R1R2",
    "r1_el_05": "R1R2", "xgb_md6_lr03": "R1R2", "xgb_md4_lr05": "R1R2",
    "mlp_h128_e4": "R3", "mlp_h128_e6": "R3", "mlp_h256_e4": "R3",
    "mlp_h256_e6": "R3", "seq_lstm": "R4", "seq_gru": "R4",
}
CONFIGS = ("ens_equal", "ens_parcorr")          # ровно 2 (DSR-2, пре-рег)


# ---------------------------------------------------------------------------
# загрузка/валидация легов + общая маска конечных (OOF-регион)
# ---------------------------------------------------------------------------

def load_legs() -> dict:
    """Загрузить 12 легов (key G), проверить shape и ИДЕНТИЧНОСТЬ масок конечных."""
    legs: dict = {}
    mask_common = None
    for tag, _cls in POOL:
        p = ROOT / LEG_DIRS[LEG_DIR_BY_TAG[tag]] / f"{tag}.S.npz"
        if not p.is_file():
            raise FileNotFoundError(f"лег {tag} не найден: {p}")
        z = np.load(p, allow_pickle=True)
        if "G" not in z.keys():
            raise KeyError(f"{p}: нет key 'G' ({list(z.keys())})")
        G = np.asarray(z["G"], dtype=DT)
        if G.shape != (N_SLOTS, N_NAMES):
            raise ValueError(f"{tag}: shape {G.shape} != ({N_SLOTS},{N_NAMES})")
        m = np.isfinite(G)
        if mask_common is None:
            mask_common = m
        else:
            if not np.array_equal(mask_common, m):
                raise AssertionError(
                    f"маски конечных легов различаются: {tag} (OOF-регионы должны совпадать)")
        prov = json.loads(str(z["provenance"])) if "provenance" in z.keys() else {}
        legs[tag] = {"G": G, "mask": m, "path": str(p.relative_to(ROOT)),
                     "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
                     "provenance": prov}
    return {"legs": legs, "mask_common": mask_common}


# ---------------------------------------------------------------------------
# нормировка (z-score по OOF-региону) + веса parcorr (фикс. формулы)
# ---------------------------------------------------------------------------

def _leg_vectors(legs: dict, mask_common: np.ndarray) -> dict:
    """Плоские векторы легов по общим конечным ячейкам (row-major), float64."""
    order = np.flatnonzero(mask_common.ravel())
    vecs = {}
    for tag, L in legs.items():
        flat = L["G"].ravel()[order]                 # (n_finite,) — все конечные
        vecs[tag] = flat
    return {"order": order, "vecs": vecs,
            "n_finite": int(order.size)}


def zscore_legs(vecs: dict, n_finite: int) -> dict:
    """z-score каждого лега по OOF-региону: z = (x − μ)/σ (mean≈0 после CS-центра)."""
    z = {}
    stats = {}
    for tag, v in vecs.items():
        mu = float(np.mean(v))
        sd = float(np.std(v))
        if not np.isfinite(sd) or sd <= 1e-30:
            raise ValueError(f"лег {tag}: degenerate σ={sd} (пустой/константа)")
        z[tag] = (v - mu) / sd
        stats[tag] = {"mu": round(mu, 8), "sigma": round(sd, 8)}
    return {"z": z, "stats": stats}


def parcorr_weights(z: dict, tags: list) -> dict:
    """Веса ens_parcorr (фикс. формула, только предсказания OOF-региона):
    ρ_{ij} = Pearson(z_i, z_j); ρ̄_i = mean_{j≠i} ρ_{ij};
    w'_i = max(0, 1 − ρ̄_i); Σw'=0 → равные; иначе нормировка на 1."""
    n = len(tags)
    Z = np.stack([z[t] for t in tags], axis=1)           # (n_finite, n)
    R = np.corrcoef(Z.T)                                  # (n, n)
    rho_bar = (R.sum(axis=1) - np.diag(R)) / max(n - 1, 1)
    w = np.clip(1.0 - rho_bar, 0.0, None)
    s = float(w.sum())
    if not np.isfinite(s) or s <= 0.0:
        w = np.full(n, 1.0 / n)
    else:
        w = w / s
    return {"tags": list(tags), "rho": R, "rho_bar": rho_bar,
            "w": w, "formula": "w_i ∝ max(0, 1 − ρ̄_i), ρ̄_i = mean pairwise Pearson "
                                "over OOF-region; Σw'=0 → equal",
            "degenerate_fallback": bool(s <= 0.0)}


def compose(Gs: dict, tags: list, weights: np.ndarray | None,
            mask_common: np.ndarray) -> tuple[np.ndarray, int]:
    """Композиция легов в матрицу (той же формы, что mask_common),
    NaN-aware, CS-центрированная (cs_center канона).

    weights=None → равные.  Для каждой ячейки: S = {леги с конечным значением};
    пусто → NaN; иначе взвешенное/простое среднее по S (cover сохранён).
    Возвращает (G_comp, n_finite_comp)."""
    n = len(tags)
    n_cells = mask_common.size
    idx = np.flatnonzero(mask_common.ravel())
    z_all = np.full((n_cells, n), np.nan, dtype=DT)
    # z-векторы легов живут в порядке `idx` (row-major по common-ячейкам)
    for k, tag in enumerate(tags):
        z_all.ravel()[idx * n + k] = Gs[tag]["z"]
    if weights is None:
        fin = np.isfinite(z_all)
        out = np.full(n_cells, np.nan, dtype=DT)
        row_any = fin.any(axis=1)
        out[row_any] = np.nanmean(z_all[row_any], axis=1)    # (n_finite_rows,)
    else:
        w = np.asarray(weights, dtype=DT)
        fin = np.isfinite(z_all)
        wsum = np.where(fin.any(axis=1), (fin * w[None, :]).sum(axis=1), np.nan)
        num = np.where(fin, z_all * w[None, :], 0.0).sum(axis=1)
        out = np.where(np.isfinite(wsum) & (wsum > 1e-30),
                       num / np.maximum(wsum, 1e-30), np.nan)
    full = np.full(mask_common.shape, np.nan, dtype=DT)
    full.ravel()[mask_common.ravel()] = out[mask_common.ravel()]
    G = cs_center(full)
    n_fin = int(np.isfinite(G).sum())
    return G, n_fin


# ---------------------------------------------------------------------------
# судья/вердикт/отчёт
# ---------------------------------------------------------------------------

def _load_judge():
    spec = importlib.util.spec_from_file_location(
        "g5_judge_20261230", str(ROOT / "scripts/diag/g5_judge_20261230.py"))
    mod = importlib.util.module_from_spec(spec)
    sys.modules["g5_judge_20261230"] = mod
    spec.loader.exec_module(mod)
    return mod


def verdict(rows: dict[str, dict]) -> dict:
    """Ворота T-20261230-G5: r_w ≥ 50 бп ∧ mean > 0 (adjusted, судья) ∧ ≥5/7 лет."""
    best = None
    for tag, r in rows.items():
        st = r["book_adj"]
        rw = st.get("r_w_bp")
        mean = st.get("mean_pct")
        ymap = r.get("by_year", {})
        pos = [str(y) for y, v in ymap.items() if y != "ALL" and isinstance(v, dict)
               and v.get("mean_pct") is not None and float(v["mean_pct"]) > 0]
        n_pos = int(len(pos))
        rw_ok = bool(rw is not None and float(rw) >= 50.0)
        mean_ok = bool(mean is not None and float(mean) > 0.0)
        years_ok = bool(n_pos >= 5)
        r["_gate"] = dict(r_w_ok=rw_ok, mean_ok=mean_ok, years_ok=years_ok,
                          n_pos_years=n_pos, pos_years=pos,
                          pass_all=bool(rw_ok and mean_ok and years_ok))
        if r["_gate"]["pass_all"] and best is None:
            best = tag
    return {"pass": bool(best), "best_config": best}


def _year_summary(by_year: dict) -> str:
    parts = [f"{y}:{v.get('mean_pct')}" for y in
             ("2019", "2020", "2021", "2022", "2023", "2024", "2025")
             if (v := by_year.get(y)) is not None]
    return " ".join(parts)


def _leg_judge_numbers() -> list[dict]:
    """Числа легов из judge-отчётов общего харнесса (сводка парада R1–R4)."""
    out = []
    for tag, _cls in POOL:
        jp = ROOT / "reports" / f"g5-judge-{tag}-20261230.json"
        if not jp.is_file():
            out.append({"tag": tag, "cls": _cls, "missing_judge": True})
            continue
        o = json.loads(jp.read_text("utf-8"))
        st = o["book_adj"]
        by_year = o.get("by_year", {})
        n_pos = sum(1 for y, v in by_year.items()
                    if y != "ALL" and isinstance(v, dict)
                    and v.get("mean_pct") is not None and float(v["mean_pct"]) > 0)
        out.append({
            "tag": tag, "cls": _cls,
            "mean_pct": st.get("mean_pct"), "r_w_bp": st.get("r_w_bp"),
            "T": st.get("turnover_T_Nav_per_month"), "n": st.get("n"),
            "omega": o.get("omega_pct_rw"), "ev_bp": o.get("ev_topk", {}).get("ev_bp_per_trade"),
            "n_pos_years": n_pos,
            "per_year": _year_summary(by_year),
        })
    return out


def _parade_summary(leg_rows: list[dict]) -> dict:
    """Классовая сводка парада R1–R4 (лучший r_w по классу) + лучший r_w/mean."""
    by_cls: dict[str, list] = {}
    for r in leg_rows:
        by_cls.setdefault(r["cls"], []).append(r)
    classes = []
    for cls in ("R1", "R2", "R3", "R4"):
        rows = by_cls.get(cls, [])
        rows = [r for r in rows if r.get("r_w_bp") is not None]
        best = max(rows, key=lambda r: float(r["r_w_bp"])) if rows else None
        classes.append({
            "cls": cls, "n_legs": len(rows),
            "best_r_w_bp": best["r_w_bp"] if best else None,
            "best_mean_pct": best["mean_pct"] if best else None,
            "best_T": best["T"] if best else None,
            "best_n_pos_years": best["n_pos_years"] if best else None,
            "best_tag": best["tag"] if best else None,
        })
    allrows = [r for r in leg_rows if r.get("r_w_bp") is not None]
    overall_best = max(allrows, key=lambda r: float(r["r_w_bp"])) if allrows else None
    return {"classes": classes,
            "overall_best_r_w_bp": overall_best["r_w_bp"] if overall_best else None,
            "overall_best_tag": overall_best["tag"] if overall_best else None}


def write_reports(rows: dict[str, dict], data: dict, runtime: dict, leg_rows: list[dict],
                  ensemble_details: dict, out_json: Path) -> Path:
    vd = verdict(rows)
    md = out_json.with_suffix(".md")
    maxday = pd.Timestamp(sorted(data["day"])[-1]).date()
    parade = _parade_summary(leg_rows)
    L = [
        "# G5 — R5 ансамбль (финал парада, T-20261230-G5): канон-книга на dividend-adjusted",
        "",
        f"- Дадасет `g5-20261230` payload `{data['payload_sha256'][:12]}…` · "
        f"{data['n_obs']} obs × {data['n_features']} фич, макс-день {maxday} "
        f"(assert ≤ 2025-04-23) · n_test=0.",
        f"- Пул: **{len(POOL)} легов** (6 R1/R2 + 4 R3 + 2 R4), готовые OOF-скоры "
        f"(key `G`, CS-центрированы, n_finite 666 379), фикс. до числа книги.",
        f"- Нормировка (фикс.): z-score каждого лега по OOF-региону "
        f"(``z=(x−μ)/σ``; μ/σ только по предсказаниям OOF, val/test/таргет не используются) — "
        f"без неё «равный» был бы доминирован MLP (σ≈0.021 против σ≈0.0034 у GBDT).",
        f"- Конфиги (DSR-2): **ens_equal** (``w=1/12``) и **ens_parcorr** "
        f"(`w_i ∝ max(0, 1 − ρ̄_i)`, ρ̄_i = средняя попарная Pearson-корр по OOF; "
        f"Σw'=0 → равные). Формула — до запуска книги; веса фиксированы на момент save.",
        f"- Ворота: **r_w ≥ 50 бп ∧ mean > 0 ∧ ≥5/7 лет** (TRIALS T-20261230-G5). "
        f"Вердикт по R5 (финал парада): **{'PASS' if vd['pass'] else 'FAIL'}** "
        f"(best `{vd['best_config']}`).",
        f"- Runtime: seed {SEED} · {runtime.get('total_elapsed_s')} с · "
        f"pytest=fast gate (см. tests/test_g5_train_r5_ens.py).",
        "",
        "## Книга ансамблей (adjusted, judge v5 risk_cap_nav=True)",
        "",
        "| конфиг | mean %/мес | r_w бп | T | c бп | Ω % | maxDD | n | "
        "EV бп | r_w≥50∧mean>0 | ≥5/7 лет | n_finite | по-годовая mean |",
        "|---|---|--:|--:|--:|--:|--:|--:|--:|:-:|:-:|--:|---|",
    ]
    for tag in CONFIGS:
        r = rows[tag]
        st = r["book_adj"]
        g = r["_gate"]
        det = ensemble_details[tag]
        L.append(
            f"| {tag} | {st['mean_pct']} | {st['r_w_bp']} | "
            f"{st['turnover_T_Nav_per_month']} | {st['c_bp']} | {r.get('omega_pct_rw')} | "
            f"{st['maxDD']} | {st['n']} | {r['ev_topk']['ev_bp_per_trade']} | "
            f"{'✓' if g['r_w_ok'] and g['mean_ok'] else '✗'} | "
            f"{'✓' if g['years_ok'] else '✗'} ({g['n_pos_years']}) | "
            f"{det['n_finite']} | {_year_summary(r['by_year'])} |")
    L += ["", "## Состав пула и веса (зафиксировано ДО числа книги)",
          "",
          "| лег | класс | z-σ | ens_equal w | ens_parcorr w | ρ̄ (средняя корр с др.) |",
          "|---|---|--:|--:|--:|--:|",
    ]
    zstats = ensemble_details["_zstats"]
    w_eq = ensemble_details["ens_equal"]["w"]           # None ≡ равные 1/12
    w_pc = ensemble_details["ens_parcorr"]["w"]
    rb = ensemble_details["ens_parcorr"]["rho_bar"]
    n_pool = len(POOL)
    for k, (tag, _cls) in enumerate(POOL):
        eq_s = f"{1.0 / n_pool:.4f}" if w_eq is None else f"{w_eq[k]:.4f}"
        L.append(f"| {tag} | {_cls} | {zstats[tag]['sigma']} | {eq_s} | "
                 f"{w_pc[k]:.4f} | {rb[k]:.3f} |")
    L += ["",
          "- Формула ens_parcorr: ρ̄_i = mean pairwise Pearson(z_i, z_j) (j != i) "
          "по OOF-региону; `w'_i = max(0, 1 − ρ̄_i)`; нормировка на 1; "
          "вырождение (Σw'=0) → равные веса.",
          f"- Корреляционная матрица ρ (OOF): "
          f"`{json.dumps(ensemble_details['ens_parcorr']['rho'].round(3).tolist(), ensure_ascii=False)}`",
          f"- Покрытие ансамбля (n_finite): equal {ensemble_details['ens_equal']['n_finite']} · "
          f"parcorr {ensemble_details['ens_parcorr']['n_finite']} "
          f"(идентичная общая маска 666 379 — cover сохранён).",
          "",
          "## Сводка парада R1–R5 (для финального вердикта G5)",
          "",
          "| класс | n_легов | лучший r_w | лучший mean | T | ≥5/7 лет | best-тэг | вердикт класса |",
          "|---|---|--:|--:|--:|--:|---|---|",
    ]
    cls_verdict = {"R1": "FAIL", "R2": "FAIL", "R3": "FAIL", "R4": "FAIL", "R5": "FAIL"}
    if vd["pass"]:
        cls_verdict["R5"] = "PASS"
    for c in parade["classes"]:
        L.append(f"| {c['cls']} | {c['n_legs']} | {c['best_r_w_bp']} | "
                 f"{c['best_mean_pct']} | {c['best_T']} | "
                 f"{'✓' if (c['best_n_pos_years'] is not None and c['best_n_pos_years'] >= 5) else '✗'} "
                 f"({c['best_n_pos_years']}) | {c['best_tag']} | {cls_verdict[c['cls']]} |")
    for tag in CONFIGS:
        r = rows[tag]
        st = r["book_adj"]
        g = r["_gate"]
        L.append(f"| {tag} (R5) | {len(POOL)} | {st['r_w_bp']} | {st['mean_pct']} | "
                 f"{st['turnover_T_Nav_per_month']} | "
                 f"{'✓' if g['years_ok'] else '✗'} ({g['n_pos_years']}) | {tag} | {cls_verdict['R5']} |")
    L += ["", "## Вердикт R5",
          "- **PASS (R5: кандидат есть → G6)**" if vd["pass"]
          else "- **FAIL (R5: кандидата нет → терминальная FAIL-ветвь парада G5, честный FAIL** "
               "с полной сводкой выше; материал для ADR-терминала G5)",
          f"- `{json.dumps(vd, ensure_ascii=False)}`",
          "",
          "## Воспроизведение",
          "```",
          ".\\scripts\\run.ps1 scripts\\diag\\g5_train_r5_ens_20261230.py",
          "```",
          "",
          "- Судья-харнесс `scripts/diag/g5_judge_20261230.py` (VER-022) — по одному "
          "прогону на скор (см. `reports/g5-judge-<cfg>-20261230.json`).",
          "- Runtime meta:", "```",
          json.dumps(runtime.get("meta", {}), ensure_ascii=False, indent=1),
          "```",
    ]
    md.write_text("\n".join(L) + "\n", encoding="utf-8")
    out_json.write_text(json.dumps({
        "ticket": "T-20261230-G5", "wave": "G5", "classes": ["R5"],
        "dataset_payload": data["payload_sha256"], "seed": SEED,
        "pool": [{"tag": t, "cls": c} for t, c in POOL],
        "normalization": "z-score per leg over shared OOF region (mu/sigma from OOF preds)",
        "configs": rows, "verdict": vd, "runtime": runtime,
        "parade": parade, "leg_judge": leg_rows,
        "reproduce": ".\\scripts\\run.ps1 scripts\\diag\\g5_train_r5_ens_20261230.py",
    }, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    return out_json


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out-dir", default="reports/g5-r5-ens-20261230",
                    help="префикс {out}.json/.md; S.npz — в {out}-scores/")
    ap.add_argument("--no-judge", action="store_true",
                    help="композиция+score только, без судьи (проверка пайплайна)")
    a = ap.parse_args(argv)

    data = load_dataset()
    gpu0 = nvidia_smi()

    t0 = time.time()
    runtime = {"meta": {"gpu0": gpu0}}
    leg_info = load_legs()
    mask_common = leg_info["mask_common"]
    order = np.flatnonzero(mask_common.ravel())
    vecs = {tag: L["G"].ravel()[order] for tag, L in leg_info["legs"].items()}
    n_finite = int(order.size)
    zr = zscore_legs(vecs, n_finite)
    pw = parcorr_weights(zr["z"], [t for t, _c in POOL])

    # собираем z-векторы в единый словарь для compose
    Gs = {tag: {"z": zr["z"][tag]} for tag, _c in POOL}

    # ---------- 1) СНАЧАЛА фиксируем веса и сохраняем скоры (до запуска книги) ----------
    score_dir = ROOT / (a.out_dir + "-scores")
    score_dir.mkdir(parents=True, exist_ok=True)
    ensemble_details: dict = {"_zstats": zr["stats"]}
    score_paths: dict[str, Path] = {}
    comps: dict[str, np.ndarray] = {}

    weights = {"ens_equal": None,
               "ens_parcorr": pw["w"]}
    ensemble_details["ens_parcorr"] = {
        "w": pw["w"], "rho": pw["rho"], "rho_bar": pw["rho_bar"],
        "formula": pw["formula"], "degenerate_fallback": pw["degenerate_fallback"],
    }
    n_fin_comp = {}
    for ci, cfg in enumerate(CONFIGS):
        Gc, nfc = compose(Gs, [t for t, _c in POOL], weights[cfg], mask_common)
        comps[cfg] = Gc
        n_fin_comp[cfg] = nfc
        prov = {
            "ticket": "T-20261230-G5", "class": "R5", "model": "ens",
            "config": cfg, "seed": SEED,
            "pool": [{"tag": t, "cls": c} for t, c in POOL],
            "n_legs": len(POOL),
            "normalization": "z-score per leg over shared OOF region (mu/sigma from OOF)",
            "weights_formula": ("equal w=1/N" if weights[cfg] is None
                                else pw["formula"]),
            "weights": (None if weights[cfg] is None
                        else [round(float(x), 6) for x in weights[cfg]]),
            "cs_center": "G[s,c]=pred−nanmean(pred,row)",
            "n_finite": int(nfc),
            "oof_folds": "1..7 (fold0 skip) — via leg OOF scores",
            "weights_finalized_before_judge": True,
            "leg_scores_sha": {tag: leg_info["legs"][tag]["sha256"][:16]
                               for tag, _c in POOL},
        }
        score_path = score_dir / f"{cfg}.S.npz"
        np.savez(score_path, G=Gc.astype(DT),
                 provenance=json.dumps(prov, ensure_ascii=False))
        score_paths[cfg] = score_path
        # дописываем n_finite/веса к деталям конфига (НЕ перезаписываем rho/rho_bar)
        d = ensemble_details.setdefault(cfg, {})
        d["w"] = (None if weights[cfg] is None
                  else [round(float(x), 6) for x in weights[cfg]])
        d["n_finite"] = int(nfc)
        print(f"=== G5 R5 {cfg}: n_finite {nfc} · saved "
              f"{score_path.relative_to(ROOT)}", flush=True)

    # ---------- 2) ТОЛЬКО ПОСЛЕ фиксации весов — судья ----------
    rows: dict[str, dict] = {}
    if not a.no_judge:
        gj = _load_judge()
        _ = gj.provider()                       # прогрев (тяжёлый, один раз)
        for cfg in CONFIGS:
            o = gj.run_one(score_paths[cfg], f"reports/g5-judge-{cfg}-20261230",
                           gj.ORACLE_NPZ, label=f"g5-{cfg}")
            o["_cls"] = "R5"
            o["_cfg"] = {"config": cfg, "pool_size": len(POOL)}
            rows[cfg] = o
            print(f"... {cfg}: n_finite {ensemble_details[cfg]['n_finite']} · "
                  f"judge done", flush=True)
    else:
        print("!! no_judge: судья не запускался")

    leg_rows = _leg_judge_numbers()
    runtime["total_elapsed_s"] = round(time.time() - t0, 1)
    runtime["git_sha"] = git_sha()
    runtime["n_finite_oof"] = n_finite

    if not rows:
        print(f"!! no_judge: только композиция+score (n_finite {n_finite}); "
              f"судья не запускался — отчёт не пишем")
        return 0

    out_json = ROOT / (a.out_dir + ".json")
    write_reports(rows, data, runtime, leg_rows, ensemble_details, out_json)
    vd = verdict(rows) if rows else {"pass": False, "best_config": None}
    summary = {"verdict": vd, "report": str(out_json),
               "elapsed_s": runtime["total_elapsed_s"],
               "n_finite": n_finite}
    if rows:
        for cfg in CONFIGS:
            st = rows[cfg]["book_adj"]
            summary[f"book_{cfg}"] = dict(mean_pct=st["mean_pct"],
                                          r_w_bp=st["r_w_bp"],
                                          n=st["n"])
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
