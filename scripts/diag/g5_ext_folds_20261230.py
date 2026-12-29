r"""G5-target — расширенные purged walk-forward фолды (PLAN-20261229 rev.5 §5 полн. CV).

Замороженный датасет ``g5-20261230`` (payload ``c0669c94…``) содержит WFCV-8
ТОЛЬКО по train-дням (<= 2023-09-12): OOF покрывает 2019‑08…2023‑09, а годы
2024/2025 остаются БЕЗ OOF. Волна G5‑target требует walk‑forward на весь
рабочий набор **2019‑01‑03…2025‑04‑23** (включая val 2023‑09‑12…2025‑04‑23),
чтобы OOF покрывал ВСЕ годы (ворота `>= 5 положительных ПОКРЫТЫХ лет`).

Этот скрипт строит **отдельный артефакт** ``data/processed/datasets/g5-20261230-cvext/``:
фолды с той же семантикой, что ``build_folds``/``fold_fit_stop_split`` датасета
(purge 8 слотов, embargo 24 слота, fold 0 — warm-up без train, fit 85%/stop 15%),
но границы фолдов считаются по ВСЕМ дням панели (<= VAL_END 2025-04-23).
Данные/фичи/таргеты замороженного датасета НЕ меняются (ADR-0071; data — frozen).

Содержимое артефакта ``g5-20261230-cvext/``:
* ``fold_indices_ext.npz`` — per-fold row-массивы ``train_f``/``fit_f``/``stop_f``/
  ``eval_f`` (f=0..7; fold 0 — warm-up), ``day_slots``/``hour_slots``/``c``/
  ``train_days``, как в датасете + ``seed``;
* ``fold_meta.json`` — fold_slots/eval_slots/start_day/end_day/rows + покрытие
  по годам (n_eval_rows per year) — для проверки ворот ">=5 покрытых лет";
* ``manifest.json`` — payload_sha256, детерминизм (canon==RERUN byte-equality).

Запуск (канон, реально):
    .\scripts\run.ps1 scripts\diag\g5_ext_folds_20261230.py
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

import g5_shared_20261230 as g5s  # noqa: E402

DATASET_DIR = ROOT / "data/processed/datasets/g5-20261230"
OUT_DIR = ROOT / "data/processed/datasets/g5-20261230-cvext"
DET_DIR = ROOT / ".tmp" / "g5-cvext-det"
SEED = g5s.SEED
VAL_END = g5s.VAL_END                                   # 2025-04-23
N_FOLDS, PURGE, EMBARGO = g5s.N_FOLDS, g5s.PURGE, g5s.EMBARGO
FIT_SHARE = 0.85


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"],
                                       cwd=str(ROOT), stderr=subprocess.DEVNULL
                                       ).decode().strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def build_ext_folds(idx: pd.DataFrame):
    """WFCV-8 фолды по ВСЕМ дням панели (⊆ 2025-04-23). Возвращает folds, дни, c."""
    slot_day = idx.groupby("slot_row")["day"].first().sort_index()
    day = np.asarray(pd.DatetimeIndex(slot_day).normalize().to_numpy(
        dtype="datetime64[D]"))
    n = int(len(day))
    day_slots = day.astype("datetime64[ns]").astype("int64")
    train_days = np.array(sorted({pd.Timestamp(d) for d in day}))
    assert pd.Timestamp(train_days[-1]).date() <= VAL_END.date(), \
        f"панель выходит за VAL_END: {train_days[-1]}"
    n_tr = int(len(train_days))
    c = [int(round(n_tr * j / N_FOLDS)) for j in range(N_FOLDS + 1)]
    folds = []
    for f in range(N_FOLDS):
        lo_i, hi_i = c[f], c[f + 1]
        start_day, end_day = train_days[lo_i], train_days[hi_i - 1]
        raw_tr = np.flatnonzero(day < start_day)
        tr_slots = raw_tr[:-PURGE] if len(raw_tr) > PURGE else np.array([], dtype=int)
        trainmask = np.zeros(n, bool)
        trainmask[tr_slots] = True
        raw_ev = np.flatnonzero((day >= start_day) & (day <= end_day))
        ev_slots = raw_ev[EMBARGO:] if len(raw_ev) > EMBARGO else np.array([], dtype=int)
        evalmask = np.zeros(n, bool)
        evalmask[ev_slots] = True
        # fit/stop: 85/15 хронологически последней части train
        fit = np.zeros(n, bool)
        stop = np.zeros(n, bool)
        tr = np.flatnonzero(trainmask)
        if len(tr):
            cut = max(1, int(round(FIT_SHARE * len(tr))))
            fit[tr[:cut]] = True
            stop[tr[cut:]] = True
        folds.append(dict(
            f=f, c0=lo_i, c1=hi_i, start_day=start_day, end_day=end_day,
            n_train_raw=int(len(raw_tr)), n_train_purged=int(len(tr_slots)),
            n_eval_raw=int(len(raw_ev)), n_eval_embargoed=int(len(ev_slots)),
            trainmask=trainmask, evalmask=evalmask, fitmask=fit, stopmask=stop))
    return folds, train_days, c, day_slots


def row_fold_masks(folds, slot_row: np.ndarray) -> dict:
    """Per-fold row-массивы по слот-маскам."""
    out: dict = {}
    for fo in folds:
        f = int(fo["f"])
        for key, mkey in (("train", "trainmask"), ("fit", "fitmask"),
                          ("stop", "stopmask"), ("eval", "evalmask")):
            slots = np.flatnonzero(fo[mkey])
            out[f"{key}_{f}"] = np.flatnonzero(np.isin(slot_row, slots))
    return out


def year_coverage(frows: dict, idx: pd.DataFrame) -> dict:
    """n_eval_rows per year (для ворот «и>=5 покрытых лет»)."""
    day = pd.to_datetime(idx["day"])
    years = np.array(day.dt.year.to_numpy(), dtype=int)
    out = {}
    for f in range(1, N_FOLDS):
        sel = frows[f"eval_{f}"]
        for y, cnt in zip(*np.unique(years[sel], return_counts=True)):
            out[str(int(y))] = out.get(str(int(y)), 0) + int(cnt)
    # и годы, покрытые eval-слотами (по уникальным дням)
    day_u = np.sort(np.unique(day.dt.normalize()))
    years_all = list(dict.fromkeys(int(y) for y in np.unique(pd.DatetimeIndex(day_u).year)))
    return {"rows_per_year": out, "years_all": years_all,
            "n_years_with_eval_rows": len(out)}


def assemble(out_dir: Path) -> dict:
    idx = pd.read_parquet(DATASET_DIR / "index.parquet")
    slot_row = idx["slot_row"].to_numpy(np.int64)
    folds, train_days, c, day_slots = build_ext_folds(idx)
    frows = row_fold_masks(folds, slot_row)
    yc = year_coverage(frows, idx)

    out_dir.mkdir(parents=True, exist_ok=True)
    npz_path = out_dir / "fold_indices_ext.npz"
    np.savez(
        npz_path,
        **{k: np.asarray(a, dtype=np.int64) for k, a in frows.items()},
        day_slots=day_slots,
        c=np.asarray(c, dtype=np.int64),
        train_days=np.asarray(
            [np.datetime64(pd.Timestamp(d), "ns").astype("int64")
             for d in train_days], dtype=np.int64),
        seed=np.asarray(SEED, dtype=np.int64),
    )
    fold_meta = []
    for fo in folds:
        f = int(fo["f"])
        fold_meta.append(dict(
            fold=f,
            train_slots=int(fo["n_train_purged"]),
            eval_slots=int(fo["n_eval_embargoed"]),
            start_day=str(pd.Timestamp(fo["start_day"]).date()),
            end_day=str(pd.Timestamp(fo["end_day"]).date()),
            n_train_rows=int(len(frows[f"train_{f}"])),
            n_eval_rows=int(len(frows[f"eval_{f}"]))))
    (out_dir / "fold_meta.json").write_text(
        json.dumps({"folds": fold_meta, "coverage": yc,
                    "source": "g5-20261230 (frozen) index.parquet"},
                   ensure_ascii=False, indent=2, default=str),
        encoding="utf-8")

    man = {
        "artifact": "g5-20261230-cvext",
        "wave": "G5-target",
        "plan": "PLAN-20261229-goal3 rev.5 §5 (extended walk-forward CV)",
        "adr": "ADR-0071",
        "git_sha": git_sha(),
        "seed": SEED,
        "source_dataset": "g5-20261230",
        "source_payload_sha256": json.loads(
            (DATASET_DIR / "manifest.json").read_text("utf-8"))["payload_sha256"],
        "val_end": str(VAL_END.date()),
        "n_slots": int(len(day_slots)),
        "n_folds": N_FOLDS, "purge_slots": PURGE, "embargo_slots": EMBARGO,
        "fit_share": FIT_SHARE, "warmup_fold": 0,
        "train_days_total": int(len(train_days)),
        "train_days_range": [str(pd.Timestamp(train_days[0]).date()),
                             str(pd.Timestamp(train_days[-1]).date())],
        "c_boundaries": [int(x) for x in c],
        "folds": fold_meta,
        "coverage": yc,
        "note": "extended walk-forward to VAL_END 2025-04-23 (full working set); "
                "frozen dataset g5-20261230 unchanged; features/targets untouched",
        "files": {"fold_indices_ext.npz": {
            "sha256": _sha256(npz_path),
            "size_bytes": int(npz_path.stat().st_size)},
            "fold_meta.json": {"sha256": _sha256(out_dir / "fold_meta.json")}},
    }
    payload_body = {k: v for k, v in man.items() if k != "payload_sha256"}
    payload = json.dumps(payload_body, ensure_ascii=False, sort_keys=True,
                         default=str).encode("utf-8")
    man["payload_sha256"] = hashlib.sha256(payload).hexdigest()
    (out_dir / "manifest.json").write_text(
        json.dumps(man, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8")
    return man


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke", action="store_true",
                    help="write under .tmp/, not data/processed/datasets/")
    ap.add_argument("--no-canontwo", action="store_true", help="skip RERUN build")
    args = ap.parse_args(argv)
    out_dir = (ROOT / ".tmp" / "datasets" / "g5-20261230-cvext") if args.smoke \
        else OUT_DIR
    if out_dir.exists() and not args.smoke:
        shutil.rmtree(out_dir)
    t0 = time.time()
    man = assemble(out_dir)

    canon_ok, det_log = True, "RERUN skipped (--no-canontwo)"
    if not args.no_canontwo:
        if DET_DIR.exists():
            shutil.rmtree(DET_DIR)
        assemble(DET_DIR)
        files = ("fold_indices_ext.npz", "fold_meta.json", "manifest.json")
        bytes_ok = all((out_dir / n).read_bytes() == (DET_DIR / n).read_bytes()
                       for n in files)
        canon_ok = bool(bytes_ok)
        det_log = (f"manifest_equal={man == json.loads((DET_DIR / 'manifest.json').read_text('utf-8'))} "
                   f"bytes_equal={bytes_ok} ({len(files)} files incl. manifest)")
        shutil.rmtree(DET_DIR)

    elapsed = round(time.time() - t0, 1)
    print(json.dumps({
        "artifact": man["artifact"], "payload_sha256": man["payload_sha256"],
        "canon_eq_rerun": canon_ok, "determinism": det_log,
        "folds": man["folds"], "coverage": man["coverage"],
        "elapsed_s": elapsed,
        "out": str(out_dir.relative_to(ROOT)),
    }, ensure_ascii=False, indent=2, default=str))
    return 0 if canon_ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
