r"""L15 — VOL-ONLY ablation: «весь эдж N5 = добыча волатильности?» (T-20261231-L15, пре-рег ДО прогона).

Контекст (7 независимых подтверждений «IC — узкое место», ADR-0073…0085): канон N5
(``trend_ret_8:GBDT xgb_md6_lr03_n800``, судья v6, 0.927 %/мес / r_w 36.41 бп / IC24 0.01886)
выбирает **волатильные** имена (σ отобранных 370 бп vs 181 бп по вселенной; corr(|G|, rv_60) = 0.4231,
L13-A risk-normalization убивает книгу 0.927 → −0.023). Прямой тест-механика: **если книга
воспроизводится GBDT, обученным ТОЛЬКО на vol/risk-фичах** (без направленных), то весь эдж = добыча
волатильности (асимметрия выплаты на высоко-RV именах при k4/H24/TP=4SL), а не направленный навык.

Дизайн (фиксирован ДО прогона, никакого выбора под результат):
  - Субстрат/таргет/фолды/модель/судья — бит-в-бит N5: g5-20261230 (adjusted, 51 фича), таргет
    ``trend_ret_8``, фолды g5-20261230-cvext 1..7, GBDT ``xgb_md6_lr03_n800`` (CUDA), судья v6 канон
    N5 (k4/H24/dec .65/floor −2%/guards/TP=4SL/rank_gate, cost 7.25). n_test=0 (assert), панель ≤2025-04-23.
  - Руки (подмножества фич g5, единственная переменная — состав фич):
      C  ALL 51                            — контроль (parity к N1 0.927/36.41, допуск 2 %)
      V  VOL-ONLY (9): rv_5/15/60, rv_5_z/15_z/60_z, atr_own, rv_15_l1, rv_60_l1
      R  VOL+RISK (V + 16 magnitude/risk/participation: range_pos, ew_mkt_vol_z, dispersion,
         overnight_gap_z, log_value, vol_z, val_z, vwap_dev, vwap_dev_l1..3, vol_z_l1..3, rank_vol_z,
         rank_vwap_dev) = 25
      D  DIR/complement = C \ R (26): ret_1h, ret_overnight, ret_intraday, hour_dir, mom_5/20,
         ret_1h_l1..3, ew_mkt_ret_1h, breadth, ret_xs_mkt/sector, rank_ret_1h, hour_* (6), days_to_exp,
         exp_window, sector_id, sector_cov, opts_cov
  - Ключевая метрика: R_frac = (V_rw / C_rw + V_mean / C_mean) / 2 — доля книги канона, воспроизведённая
    чистой волатильностью. Вспомогательно: R_frac_R (для руки R), D-рука (направленные одни) для контраста.

Контракт-вердикт (пре-рег, фиксирован; это ДИАГНОСТИКА, не кандидат):
  - R_frac ≥ 0.80            → VOL-CONFIRMED: «весь эдж N5 = добыча волатильности» (7-е подтверждение
    IC-узкого-места; следствие: на текущем gating потолок ≈1.0–1.1 %/мес (L5) ≪ 3.0 — следующий шаг —
    новый контур / зона владельца (L9 FORTS / смена объекта-данных), не направленный скор).
  - 0.50 ≤ R_frac < 0.80     → PARTIAL: волатильность доминирует, но не единственна; слабый
    не-волатильностный остаток существует.
  - R_frac < 0.50            → VOL-REFUTED: чистая волатильность НЕ объясняет книгу — в каноне есть
    не-волатильностный (направленный/информационный) эдж сверх волатильности ⇒ переоткрыть контур
    направленного сигнала (следующий шаг формулируется по месту).
  - Инструмент валиден только при parity C == N1 до любых выводов о V/R/D.
  - Дополнительно отчитываются: D_frac, IC24/IC8 по рукам, vol_sel corr(|G|, rv_60), by_year.

Запуск (CUDA, fail-fast RULES §6):
    .\scripts\run.ps1 scripts\diag\g8_l15_volonly_20261231.py [--smoke] [--skip-existing]
Отчёт: reports/g8-l15-volonly-20261231.{json,md}; скоры: reports/_ver_a1_l15-scores/*.S.npz.
test не читается (n_test=0).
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
import torch

ROOT = Path(__file__).resolve().parents[2]
for _p in ("src", "scripts", "scripts/diag"):
    if str(ROOT / _p) not in sys.path:
        sys.path.insert(0, str(ROOT / _p))

import g6_train_eval_20261230 as H6  # noqa: E402

SEED = 20261231
DT = np.float32
G5N5 = ROOT / "scripts/diag/g8_n5_book_20261231.py"
SCORES_DIR = ROOT / "reports/_ver_a1_l15-scores"
REPORT = ROOT / "reports/g8-l15-volonly-20261231"

CONFIG = "xgb_md6_lr03_n800"
TARGET = "trend_ret_8"
N1_CTRL = dict(mean=0.927, r_w=36.41, n=1350)
TOL = 0.02
GATE = dict(k=4, H=24)

# --- пре-рег: состав рук (имена фич g5; индексы вычисляются в runtime по feature_names) ---
VOL_NAMES = ["rv_5", "rv_15", "rv_60", "rv_5_z", "rv_15_z", "rv_60_z",
             "atr_own", "rv_15_l1", "rv_60_l1"]
RISK_NAMES = ["range_pos", "ew_mkt_vol_z", "dispersion", "overnight_gap_z", "log_value",
              "vol_z", "val_z", "vwap_dev", "vwap_dev_l1", "vwap_dev_l2", "vwap_dev_l3",
              "vol_z_l1", "vol_z_l2", "vol_z_l3", "rank_vol_z", "rank_vwap_dev"]
ARMS = {
    "C": dict(tag="C_all51", kind="all", label="ALL 51 (parity-контроль)"),
    "V": dict(tag="V_volonly9", kind="names", names=tuple(VOL_NAMES),
              label="VOL-ONLY (rv ladders + atr) 9"),
    "R": dict(tag="R_volrisk25", kind="names", names=tuple(VOL_NAMES + RISK_NAMES),
              label="VOL+RISK (vol + magnitude/risk/participation) 25"),
    "D": dict(tag="D_direction26", kind="complement", label="DIR/context (C \\ R) 26"),
}


def _import(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def git_sha() -> str:
    import subprocess
    return subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                          capture_output=True, text=True,
                          cwd=str(ROOT)).stdout.strip()


def sha256_path(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _nvidia() -> str:
    try:
        import subprocess
        out = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=15)
        return out.stdout.strip().splitlines()[0].strip() if out.stdout.strip() else "n/a"
    except Exception:  # noqa: BLE001
        return "n/a"


def arm_subset(base: dict, fnames_all: list, sel: list[int]) -> dict:
    """Подмножество фич g5 (одна и та же сетка/index/targets/folds)."""
    d = dict(base)
    Xf = np.asarray(base["X"], dtype=DT)
    d["X"] = np.ascontiguousarray(Xf[:, sel], dtype=DT)
    d["feature_names"] = [fnames_all[i] for i in sel]
    d["n_features"] = len(sel)
    return d


def make_arm_data(base: dict, fnames_all: list, arm: str) -> dict:
    """Собирает X-подмножество для руки (индексы по feature_names, валидируются runtime)."""
    by_name = {n: i for i, n in enumerate(fnames_all)}
    spec = ARMS[arm]
    if arm == "C":
        return arm_subset(base, fnames_all, list(range(len(fnames_all))))
    if arm == "V" or arm == "R":
        miss = [n for n in spec["names"] if n not in by_name]
        if miss:
            raise SystemExit(f"L15 {arm}: недостающие фичи {miss}")
        sel = [by_name[n] for n in spec["names"]]
        return arm_subset(base, fnames_all, sel)
    # D = C \ R
    r_sel = {by_name[n] for n in ARMS["R"]["names"]}
    sel = [i for i in range(len(fnames_all)) if i not in r_sel]
    return arm_subset(base, fnames_all, sel)


def train_and_save(data: dict, arm: str, gpu_before: str) -> dict:
    axis = {"name": TARGET, "target": TARGET, "kind": "reg"}
    G, oof, meta = H6.train_score(data, CONFIG, axis, device="cuda:0")
    spec = ARMS[arm]
    prov = {
        "ticket": "T-20261231-L15", "arm": arm, "tag": spec["tag"],
        "label": spec["label"], "target": TARGET, "config": CONFIG, "seed": SEED,
        "n_features": int(data["n_features"]),
        "features": list(data["feature_names"]),
        "cs_center": "G[s,c]=pred−nanmean(pred,row)", "oof_folds": "1..7 ext CV (cvext)",
        "training": "xgb hist/cuda (fail-fast RULES §6); impute/CS-center — g5_target_train",
        "n_finite": int(np.isfinite(G).sum()),
        "oof_sha256": hashlib.sha256(np.asarray(oof, dtype=np.float64).tobytes()).hexdigest()[:16],
        "gpu_util_before": gpu_before,
    }
    SCORES_DIR.mkdir(parents=True, exist_ok=True)
    path = SCORES_DIR / f"{spec['tag']}.S.npz"
    np.savez(path, G=np.asarray(G, dtype=np.float64),
             oof=np.asarray(oof, dtype=np.float64),
             provenance=json.dumps(prov, ensure_ascii=False))
    return {"path": path, "G": G, "oof": oof, "meta": meta, "prov": prov}


def vol_sel_simple(G: np.ndarray, RV: np.ndarray) -> float | None:
    m = np.isfinite(G) & np.isfinite(RV)
    if m.sum() < 1000:
        return None
    a = np.abs(np.asarray(G, dtype=np.float64))[m]
    v = np.asarray(RV, dtype=np.float64)[m]
    return round(float(np.corrcoef(a, v)[0, 1]), 4)


def fmt(f, nd=3):
    return None if f is None else round(float(f), nd)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--skip-existing", action="store_true")
    a = ap.parse_args(argv)
    todo = ("C", "V") if a.smoke else tuple(ARMS)
    t0 = time.time()

    if not torch.cuda.is_available() and not a.skip_existing:
        raise SystemExit("require_cuda: CUDA недоступен — CPU-обучение запрещено (RULES §6)")

    H6.g5t().set_determinism()
    base = H6.g5t().load_dataset()
    fnames_all = list(base["feature_names"])
    assert len(fnames_all) == 51, f"g5 features != 51: {len(fnames_all)}"
    panel_max = str(pd.Timestamp(max(pd.Timestamp(d) for d in base["day"])).date())
    assert pd.Timestamp(panel_max) <= pd.Timestamp("2025-04-23"), f"панель > {panel_max}"
    assert not (base["index"]["split"] == "test").any(), "test в датасете (запрещено)"
    print(f"L15 grid: n {base['n_obs']} · features {len(fnames_all)} · panel {panel_max} · "
          f"n_test=0", flush=True)

    # состав фич рук (runtime-валидация индексов)
    for arm in todo:
        d = make_arm_data(base, fnames_all, arm)
        print(f"[arm] {arm} {ARMS[arm]['tag']}: n_features {d['n_features']} "
              f"({ARMS[arm]['label']})", flush=True)
        assert len(set(d["feature_names"])) == len(d["feature_names"]), "дубли имён фич"

    # rv_60 для vol_sel — adjusted, канон-инструмент (консистентно L13/L14: canon 0.4231)
    RV = np.full((H6.g5t().N_SLOTS, H6.g5t().N_NAMES), np.nan, dtype=np.float64)
    i_rv = fnames_all.index("rv_60")
    rv_vals = np.asarray(base["X"][:, i_rv], dtype=np.float64)
    fin = np.isfinite(rv_vals)
    RV[base["slot_row"][fin], base["name_col"][fin]] = rv_vals[fin]

    n5 = _import(G5N5, "g8_n5_book_20261231")
    ec, mod, p, judge, G_n5 = n5.fixture()
    n1d = H6.n1()

    gpu_before = _nvidia()
    trained: dict[str, dict] = {}
    for arm in todo:
        tag = ARMS[arm]["tag"]
        p_existing = SCORES_DIR / f"{tag}.S.npz"
        if a.skip_existing and p_existing.is_file():
            z = np.load(p_existing, allow_pickle=True)
            Gp = np.asarray(z["G"])
            try:
                nf = int(json.loads(str(z["provenance"]))["n_features"])
            except Exception:  # noqa: BLE001
                nf = None
            trained[arm] = dict(path=p_existing, G=Gp, skipped=True, n_features=nf)
            print(f"... {tag}: skip-existing ({p_existing.name})", flush=True)
            continue
        t_arm = time.time()
        d = make_arm_data(base, fnames_all, arm)
        res = train_and_save(d, arm, gpu_before)
        trained[arm] = res
        print(f"=== L15 train {arm} ({tag}, {d['n_features']} фич): "
              f"{time.time()-t_arm:.1f}s · n_finite {np.isfinite(res['G']).sum()}", flush=True)

    # книга + IC + vol_sel + by_year для каждой руки
    rows: dict[str, dict] = {}
    for arm in todo:
        st, resb = n5.book_raw(p, judge, trained[arm]["G"], k=n5.CFG["k"], H=n5.CFG["H"],
                               guards=n5.CFG["guards"], dec=n5.CFG["dec"])
        r = dict(
            mean_pct=fmt(st["mean_pct"]), p5=fmt(st["p5"]), worst=fmt(st["worst"]),
            maxDD=fmt(st["maxDD"]), n=int(st["n"]), T=fmt(st.get("turnover_T_Nav_per_month")),
            cost=fmt(st["cost"]), c_bp=fmt(st["c_bp"]), r_w_bp=fmt(st["r_w_bp"]),
            n_test=int(st["n_test"]))
        by = n1d.by_year(resb, p["sh_adj"])
        r["by_year"] = {str(y): {kk: (round(float(v), 3) if isinstance(v, float) else int(v))
                                 for kk, v in dict(by[str(y)]).items()}
                        for y in range(2019, 2026) if str(y) in by}
        ic = ec.gj.ic_auc_report(trained[arm]["G"], ec.panel)
        r["ic8"] = fmt(ic.get("ic_h8_mean"))
        r["ic24"] = fmt(ic.get("ic_h24_mean"))
        r["vol_sel"] = vol_sel_simple(trained[arm]["G"]
                                      if trained[arm]["G"].shape == (ec.panel.n, ec.panel.m)
                                      else ec.gj.load_score_matrix(trained[arm]["path"],
                                                                   (ec.panel.n, ec.panel.m)), RV)
        rows[arm] = r
        print(f"[book] {arm}: mean {r['mean_pct']} · r_w {r['r_w_bp']} · IC24 {r['ic24']} · "
              f"vol_sel {r['vol_sel']}", flush=True)

    # --- parity контроля C (допуск 2 %) ДО выводов ---
    c = rows["C"]
    parity = dict(
        mean_diff=round(c["mean_pct"] - N1_CTRL["mean"], 4),
        r_w_diff=round((c["r_w_bp"] or 0.0) - N1_CTRL["r_w"], 3),
        n_diff=int(c["n"] - N1_CTRL["n"]),
        pass_=bool(abs(c["mean_pct"] - N1_CTRL["mean"]) <= 0.01
                   and abs((c["r_w_bp"] or 0.0) - N1_CTRL["r_w"]) <= 0.1
                   and abs(c["n"] - N1_CTRL["n"]) <= N1_CTRL["n"] * TOL))

    # --- контракт L15 (пре-рег, ДИАГНОСТИКА) ---
    def frac(a_name: str) -> dict | None:
        r = rows[a_name]
        if c["mean_pct"] is None or c["r_w_bp"] is None or r["mean_pct"] is None or r["r_w_bp"] is None:
            return None
        fm = r["mean_pct"] / c["mean_pct"]
        fr = r["r_w_bp"] / c["r_w_bp"]
        return dict(mean_frac=round(fm, 3), rw_frac=round(fr, 3),
                    avg_frac=round((fm + fr) / 2.0, 3))

    v_frac = frac("V") if "V" in rows else None
    r_frac = frac("R") if "R" in rows else None
    d_frac = frac("D") if "D" in rows else None

    ravg = None if v_frac is None else v_frac["avg_frac"]
    if ravg is None:
        verdict, vnote = "NO-VERDICT", "vol-рука V отсутствует/нет книг (smoke?)"
    elif ravg >= 0.80:
        verdict = "VOL-CONFIRMED"
        vnote = ("«весь эдж N5 = добыча волатильности» (7-е подтверждение IC-узкого-места): "
                 "GBDT на чистых vol-фичах воспроизводит ≥80 % книги канона; на текущем gating "
                 "потолок ≈1.0–1.1 %/мес (L5) ≪ 3.0 → следующий шаг — новый контур / зона владельца "
                 "(L9 FORTS, ADR-0080), не направленный скор")
    elif ravg >= 0.50:
        verdict = "PARTIAL"
        vnote = ("волатильность доминирует, но не единственна: vol-фичи дают 50–80 % книги; слабый "
                 "не-волатильностный остаток существует → следующий шаг — извлечь и измерить остаток")
    else:
        verdict = "VOL-REFUTED"
        vnote = ("чистая волатильность НЕ объясняет книгу (vol-фичи < 50 % книги): в каноне есть "
                 "не-волатильностный направленный/информационный эдж сверх волатильности → "
                 "переоткрыть контур направленного сигнала")

    out = dict(
        step="L15 VOL-ONLY ablation: «весь эдж N5 = добыча волатильности?» (T-20261231-L15, пре-рег)",
        date="2026-12-31", seed=SEED, config=CONFIG, target=TARGET, git_sha=git_sha(),
        arms={arm: {"tag": ARMS[arm]["tag"], "label": ARMS[arm]["label"],
                    "n_features": len(list(ARMS[arm].get("names", ())) or (51 if arm == "C" else 26))}
              for arm in todo},
        parity=parity,
        rows={arm: rows[arm] for arm in todo},
        R_frac=dict(V=v_frac, R=r_frac, D=d_frac),
        verdict=dict(level=verdict, R_frac_avg=ravg, note=vnote),
        elapsed_s=round(time.time() - t0, 1),
    )
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.with_suffix(".json").write_text(json.dumps(out, ensure_ascii=False, indent=2),
                                           encoding="utf-8")
    md = render_md(out)
    REPORT.with_suffix(".md").write_text(md, encoding="utf-8")
    print(md, flush=True)
    return 0 if parity["pass_"] else 2


def render_md(o: dict) -> str:
    L = []
    L.append(f"# L15 — VOL-ONLY ablation: «весь эдж N5 = добыча волатильности?» "
             f"({o['config']}, {o['target']}, seed {o['seed']})")
    L.append("")
    L.append("**Гипотеза (пре-рег T-20261231-L15, TRIALS, ДО прогона):** канон 0.927/36.41 выбирает "
             "волатильные имена (corr(|G|,rv_60)=0.4231; L13-A kill); если GBDT на ТОЛЬКО vol-фичах "
             "реконструирует книгу → эдж = добыча волатильности, не направленный навык.")
    L.append("")
    L.append(f"- git `{o['git_sha']}` · руки: " +
             "; ".join(f"{a} {v['tag']} ({v['label']}, {v['n_features']} фич)"
                       for a, v in o["arms"].items()))
    L.append(f"- parity контроля C: mean **{o['rows']['C']['mean_pct']}** / r_w "
             f"**{o['rows']['C']['r_w_bp']}** / n {o['rows']['C']['n']} vs N1 "
             f"{o['parity']} (инструмент валиден ТОЛЬКО при pass)") 
    L.append("")
    L.append("| рука | состав | mean %/м | r_w бп | IC24 | IC8 | vol_sel | n | T | maxDD |")
    L.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for arm in o["arms"]:
        r = o["rows"][arm]
        L.append(f"| {arm} | {o['arms'][arm]['label']} | {r['mean_pct']} | {r['r_w_bp']} | "
                 f"{r['ic24']} | {r['ic8']} | {r['vol_sel']} | {r['n']} | {r['T']} | {r['maxDD']} |")
    L.append("")
    L.append(f"**R_frac (доля книги канона, воспроизведённая рукой):** V {o['R_frac']['V']}, "
             f"R {o['R_frac']['R']}, D {o['R_frac']['D']} (avg_frac = (mean_frac+rw_frac)/2)")
    L.append("")
    L.append(f"**ВЕРДИКТ: {o['verdict']['level']}** (R_frac_avg "
             f"{o['verdict']['R_frac_avg']}). _{o['verdict']['note']}_")
    L.append("")
    for arm in o["arms"]:
        r = o["rows"][arm]
        if "by_year" not in r or not r["by_year"]:
            continue
        L.append(f"### by_year {arm}")
        L.append("")
        L.append("| год | mean %/м | T | r_w бп | n |")
        L.append("|---|---|---|---|---|")
        for y in range(2019, 2026):
            if str(y) in r["by_year"]:
                b = r["by_year"][str(y)]
                L.append(f"| {y} | {b.get('mean_pct')} | {b.get('T')} | {b.get('r_w_bp')} | "
                         f"{b.get('n')} |")
        L.append("")
    L.append(f"Элапс: {o['elapsed_s']} с. `test`/буфер не читались (n_test=0 assert в книге); "
             "CUDA-обучение (RULES §6); reduced ver 2/2 после прогона.")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    raise SystemExit(main())
