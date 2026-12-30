"""G8 (PLAN-20261230 N4) — производные риск-нормализованные таргеты ``g8-20261230``.

Шаг N4 «таргеты и модели под деньги» (PLAN §N4): ``ret/σ_trailing`` (risk-normalized)
на h4/h8/h24.  АРТЕФАКТ — только производные таргеты (N_obs × 3), та же сетка
``g5-20261230``: index/features/folds из g5/cvext НЕ дублируются (ссылка по payload).

Методика (без дрейфа, из frozen-колонок):
    ret_sigma_hh = ret_net_hh / max(rv_60 * sqrt(hh), 1e-3 * sqrt(hh))

* ``ret_net_h{4,8,24}`` — frozen g5 ``targets.raw`` (div-adjusted, net 14.5 бп RT);
* ``rv_60`` — frozen g5 ``features.raw`` (trailing 60-бар own-σ по часовым возвратам,
  включ. текущий бар → PIT as-of слота; floor 1e-3·√hh < p5 rv_60 = 0.00243·√hh).

Ограничения/честность: day.max ≤ 2025-04-23 (assert, n_test=0); только frozen-колонки;
CPU-only, без RNG; canon == RERUN побайтово; все оценки — dividend-adjusted (ADR-0071).

Запуск (Windows PowerShell):
    .\\scripts\\run.ps1 scripts\\diag\\g8_dataset_20261230.py
"""
from __future__ import annotations

import argparse
import hashlib
import json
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

G5_DIR = ROOT / "data/processed/datasets/g5-20261230"
OUT_REL = Path("data/processed/datasets/g8-20261230")
DET_REL = Path(".tmp/g8-detcheck")
REPORT_STEM = "reports/g8-dataset-20261230"

N_TARGETS = 3
TARGET_NAMES = ["ret_sigma_h4", "ret_sigma_h8", "ret_sigma_h24"]
HORIZONS = {"ret_sigma_h4": 4, "ret_sigma_h8": 8, "ret_sigma_h24": 24}
RET_COL = {"4": "ret_net_h4", "8": "ret_net_h8", "24": "ret_net_h24"}
RV_COL = "rv_60"
SIGMA_FLOOR_H1 = 1e-3


def git_sha() -> str:
    return subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                          capture_output=True, text=True).stdout.strip()


def sha256_path(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build(out_dir: Path) -> tuple[dict, dict]:
    """Построить производные таргеты в ``out_dir`` (canon). Возвращает manifest."""
    man5 = json.loads((G5_DIR / "manifest.json").read_text("utf-8"))
    fn5 = json.loads((G5_DIR / "feature_names.json").read_text("utf-8"))
    tn5 = json.loads((G5_DIR / "target_names.json").read_text("utf-8"))
    idx = pd.read_parquet(G5_DIR / "index.parquet")
    n = int(man5["N_obs"])
    assert len(idx) == n, f"index rows {len(idx)} != N_obs {n}"
    assert set(idx["split"].unique()) <= {"train", "val"}, "split содержит нестандартные метки"

    day = pd.to_datetime(idx["day"])
    assert day.max() <= pd.Timestamp("2025-04-23 23:00"), "test/буфер прочитан (запрещено)"
    assert not (idx["split"] == "test").any(), "test в датасете (запрещено)"

    nf = int(man5["n_features"])
    nt = int(man5["n_targets"])
    X = np.memmap(G5_DIR / "features.raw", dtype="float32", mode="r", shape=(n, nf))
    Y = np.memmap(G5_DIR / "targets.raw", dtype="float32", mode="r", shape=(n, nt))
    i_rv = fn5.index(RV_COL)
    rv = np.asarray(X[:, i_rv], dtype=np.float64)

    cols = {name: np.full(n, np.nan, dtype=np.float32) for name in TARGET_NAMES}
    for name, hh in HORIZONS.items():
        i_ret = tn5.index(RET_COL[str(hh)])
        ret = np.asarray(Y[:, i_ret], dtype=np.float64)
        sig = np.maximum(rv * np.sqrt(hh), SIGMA_FLOOR_H1 * np.sqrt(hh))
        with np.errstate(divide="ignore", invalid="ignore"):
            rs = ret / sig
        cols[name] = np.where(
            np.isfinite(ret) & np.isfinite(rv) & (sig > 0.0),
            rs, np.nan).astype(np.float32, copy=False)

    ext = np.column_stack([cols[n] for n in TARGET_NAMES])   # (n, 3)
    out_dir.mkdir(parents=True, exist_ok=True)
    ext_path = out_dir / "ext_targets.raw"
    mm = np.memmap(ext_path, dtype="float32", mode="w+", shape=ext.shape)
    mm[:] = ext
    mm.flush()
    del mm
    (out_dir / "ext_target_names.json").write_text(
        json.dumps(TARGET_NAMES, ensure_ascii=False, indent=1), encoding="utf-8")
    del X, Y, ext

    # NA-статистика по таргетам и годам
    fz = np.memmap(ext_path, dtype="float32", mode="r", shape=(n, N_TARGETS))
    E = np.asarray(fz[:, :])
    del fz
    years = day.dt.year.to_numpy()
    per_target: dict = {}
    for j, nm in enumerate(TARGET_NAMES):
        a = E[:, j]
        fin = a[np.isfinite(a)]
        per_target[nm] = {
            "n_nan": int(np.isnan(a).sum()),
            "nan_share": round(float(np.isnan(a).mean()), 6),
            "nonnan": int(len(fin)),
            "min": round(float(np.min(fin)), 5) if len(fin) else None,
            "median": round(float(np.median(fin)), 5) if len(fin) else None,
            "max": round(float(np.max(fin)), 5) if len(fin) else None,
            "std": round(float(np.std(fin)), 5) if len(fin) else None,
        }
    by_year = {}
    for y in np.unique(years):
        m = years == y
        valid = np.isfinite(E[m, :])
        by_year[int(y)] = {
            "n_finite": int(valid.sum()),
            "nan_share": round(float(1.0 - valid.mean()), 6),
            "n_rows": int(m.sum()),
        }
    # ранговое сходство каждой оси с raw-эталоном (одноимённый ret_net)
    rank_corr = {}
    rng = np.random.RandomState(20261230)
    for name, hh in HORIZONS.items():
        i_ret = tn5.index(RET_COL[str(hh)])
        Y2 = np.memmap(G5_DIR / "targets.raw", dtype="float32", mode="r", shape=(n, nt))
        ret = np.asarray(Y2[:, i_ret], dtype=np.float64)
        del Y2
        j = TARGET_NAMES.index(name)
        ok = np.isfinite(ret) & np.isfinite(E[:, j])
        ix = rng.choice(np.flatnonzero(ok), size=min(300_000, int(ok.sum())),
                        replace=False)
        a, b = ret[ix], E[ix, j]
        rank_corr[name] = round(float(np.corrcoef(
            np.argsort(np.argsort(a)), np.argsort(np.argsort(b)))[0, 1]), 5)
    del E

    sha_f = sha256_path(ext_path)
    manifest = {
        "dataset": "g8-20261230",
        "plan": "PLAN-20261230 N4 (spec research/N4-targets-and-models-spec-20261230.md)",
        "N_obs": int(n),
        "n_targets": N_TARGETS,
        "target_names": TARGET_NAMES,
        "formula": "ret_sigma_hh = ret_net_hh / max(rv_60*sqrt(hh), 1e-3*sqrt(hh))",
        "ret_source": "frozen g5 targets.raw (ret_net_h{4,8,24})",
        "sigma_source": "frozen g5 features.raw (rv_60, trailing 60-bar own-std, PIT)",
        "sigma_floor_h1": SIGMA_FLOOR_H1,
        "val_end": str(man5["val_end"]),
        "ref_g5_payload_sha256": man5["payload_sha256"],
        "row_order": "g5-20261230/index.parquet (secid,day,hour) verbatim",
        "git_sha": git_sha(),
        "files": {
            "ext_targets.raw": {"sha256": sha_f, "dtype": "float32", "shape": list((n, N_TARGETS))},
            "ext_target_names.json": {"sha256": sha256_path(out_dir / "ext_target_names.json")},
        },
        "payload_sha256": sha_f,
        "per_target": per_target,
        "by_year_nonnan": by_year,
        "rank_corr_vs_raw_ret": rank_corr,
    }
    meta = {"elapsed": round(time.time() - (globals().get("_t0", time.time())), 1)}
    return manifest, meta


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--skip-report", action="store_true")
    ap.add_argument("--out", default=None, help="каталог сборки (только для отладки/RERUN)")
    ap.add_argument("--no-canon-two", action="store_true", help="skip RERUN build+compare")
    args = ap.parse_args(argv)

    out_dir = Path(args.out) if args.out else ROOT / OUT_REL
    globals()["_t0"] = time.time()
    man, meta = build(out_dir)
    out_json = ROOT / (REPORT_STEM + ".json")
    out_md = ROOT / (REPORT_STEM + ".md")

    det_ok, det_log = True, "canon build (RERUN пропущен)"
    if not args.no_canon_two and not args.out:
        det_dir = ROOT / DET_REL
        if det_dir.exists():
            import shutil
            shutil.rmtree(det_dir)
        man2, _ = build(det_dir)
        same = (man2["files"] == man["files"])
        f_names = ["ext_targets.raw", "ext_target_names.json"]
        pairs = [(out_dir / f, det_dir / f) for f in f_names]
        bytes_ok = all(open(a, "rb").read() == open(b, "rb").read() for a, b in pairs)
        det_ok = bool(same and bytes_ok)
        det_log = ("canon == RERUN byte-equal: files " +
                   ("OK" if bytes_ok else "MB MISMATCH") +
                   ", manifests " + ("OK" if same else "MISMATCH"))

    report = dict(dataset="g8-20261230", payload_sha256=man["payload_sha256"],
                  N_obs=man["N_obs"], n_targets=man["n_targets"],
                  ref_g5_payload_sha256=man["ref_g5_payload_sha256"],
                  determinism_ok=bool(det_ok), determinism=det_log,
                  git_sha=man["git_sha"], per_target=man["per_target"],
                  by_year_nonnan=man["by_year_nonnan"],
                  rank_corr_vs_raw_ret=man["rank_corr_vs_raw_ret"],
                  formula=man["formula"], sigma_floor_h1=man["sigma_floor_h1"],
                  elapsed=meta["elapsed"])
    (out_dir / "manifest.json").write_text(
        json.dumps(man, ensure_ascii=False, indent=1), encoding="utf-8")

    if not args.skip_report:
        L = [
            "# G8 — производные риск-нормализованные таргеты (N4, T-20261230-N4)",
            "",
            f"- Датасет `g8-20261230`: **только производные таргеты** {N_TARGETS} "
            f"(N_obs {man['N_obs']} × {N_TARGETS}), сетка g5 (index/features/folds — из g5, "
            f"не дублируются). payload `{man['payload_sha256'][:12]}…` · git `{man['git_sha']}`.",
            "- Формула: `ret_sigma_hh = ret_net_hh / max(rv_60·√hh, 1e-3·√hh)` — из frozen "
            "g5-колонок (`ret_net_h{4,8,24}`, `rv_60`), без пересчёта панели (нет дрейфа); "
            "σ_trailing PIT (rv_60 — trailing 60 own-баров, включ. текущий).",
            "- canon == RERUN: **" + ("PASS" if det_ok else "FAIL") + "** — " + det_log + ".",
            "- `day.max` ≤ 2025-04-23 (assert), n_test=0.",
            "",
            "| target | nonnan | nan% | median | std | min | max | rank-corr vs raw ret |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for name in TARGET_NAMES:
            p = man["per_target"][name]
            L.append(
                f"| {name} | {p['nonnan']} | {p['nan_share']*100:.3f} | {p['median']} | "
                f"{p['std']} | {p['min']} | {p['max']} | {man['rank_corr_vs_raw_ret'][name]} |")
        L += ["", "| год | n_rows | n_finite | nan % |", "|---|---:|---:|---:|"]
        for y, v in man["by_year_nonnan"].items():
            L.append(f"| {y} | {v['n_rows']} | {v['n_finite']} | {v['nan_share']*100:.3f} |")
        L += ["", "## Воспроизведение", "```",
              ".\\scripts\\run.ps1 scripts\\diag\\g8_dataset_20261230.py", "```"]
        out_md.write_text("\n".join(L) + "\n", encoding="utf-8")
    out_json.write_text(
        json.dumps(report, ensure_ascii=False, indent=1, default=str),
        encoding="utf-8")
    print(json.dumps({"dataset": "g8-20261230", "payload_sha256": man["payload_sha256"],
                      "determinism_ok": bool(det_ok), "elapsed_s": meta["elapsed"]},
                     ensure_ascii=False))
    return 0 if det_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
