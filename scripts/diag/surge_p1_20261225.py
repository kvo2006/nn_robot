"""SURGE P1 — канон-раннер абляций ΔIC групп df-c1 (PLAN-20261224v, P1, пре-рег
T-20261224-83 + AMEND-3, 2026-12-25). GPU-раннер (XGBoost-CUDA fail-fast; CPU
только явно при суммарно <= 2 ч).

Протокол (AMEND-3, §0.1c п.2 — метод исполнителя):

1. **df-c1** — immutable артефакт ``data/processed/datasets/df-c1-20261225/``:
   ``features.raw`` float32 (N_obs=1,197,785, 62 канона df-h1 + новые колонки),
   ``targets.raw`` float32 (…,12), ``index.parquet`` (плоская
   secid/day/hour/slot_row/name_col/split), ``feature_names.json`` /
   ``target_names.json``, **``group.json`` (колонка -> "base"|"micro"|"cross"|"cal")**,
   ``manifest.json`` (dtype/shape/SHA256 — ADR-0046).  Харнесс **не хардкодит
   имена новых колонок**: состав конфигов — из ``group.json`` (единый источник
   истины). Чтение только; писать в артефакт запрещено.

2. **CV**: ``hg_d3_cv.cv_folds(index, n_folds=8, purge_own=8, embargo_own=24)``
   (fold 0 warm-up, обучаемые fold > 0).  Как в H2 — строки датасета relabel
   ``split->train``, чтобы OOF покрывал train+val (≤ VAL_END) — IC сопоставим с
   каноном P0.  Impute: ``fold_stats`` (per-feature median на train-фолде) +
   ``impute(standardize=False)`` — GBDT-путь H2 (документировано: GBDT-rank НЕ
   стандартизуется).

3. **Модель**: GBDT L2-rank ``hh_b1_gbdr_rank.fit_predict_gbdt_rank``,
   заморозка B1 (lr 0.05, num_leaves 63, min_child_samples 200, subsample 0.8,
   colsample 0.8, n_estimators=400, N_GRADES=32, seed=0); **y_rank = rank_pct_h8**
   (канон P0 orc-таргет; документировано).  Движок: GPU (auto: lgb-GPU нет в
   pip-сборке -> **XGBoost-CUDA** ``rank:pairwise``), fail-fast без тихого CPU;
   CPU только явно.  Одинаковый движок на все конфиги (фиксируется в run.json:
   device + fit_time).

4. **Конфиги**: base(62; group=="base"), +G1(micro), +G2(cross), +G3(cal),
   full(base+micro+cross+cal).  OOF-скор -> S-матрица
   ``build_oof_score_matrix`` (n_slots x 153).

5. **IC**: ``rank_ic(z(S) + λ·z(orc), ret24)`` — метод канона P0 (λ=0.10,
   orc=rank_pct_h8, ret24=ret_net_h24, per-slot ранг-процентиль Pearson,
   min_names=20; ``_zs/_xrank/rank_ic`` — дословная копия
   ``surge_d0_20261224``: λ=0.05→0.0983, 0.075→0.1171, 0.1→0.1353, 0.2→0.204).

6. **Парный bootstrap**: resample фолдов с возвратом, B=1000, seed=20261225;
   ΔIC(X)=IC(base+X)−IC(base), CI 2.5–97.5 %.  **PASS = ΔIC ≥ +0.01 ∧ CI ∌ 0**;
   группа ΔIC < +0.01 — отбрасывается из full → ``selected = base + PASS-группы``.

7. **Гейт G2**: full blended IC ≥ 0.135.

8. **Детерминизм**: без RNG (кроме bootstrap); payload = отчёт без
   generated_utc/elapsed_s, sha256.  Канон==RERUN ×2: два независимых процесса,
   S-матрицы в ``<out>.S.npz``, сверка ``--compare <other-stem>`` (побайтово —
   на CPU; до tolerance — на GPU-движке: max|ΔS| <= 1e-3, |ΔIC| <= 1e-3).

9. **--verify-canon-table**: метод-сверка с каноном P0 на РЕАЛЬНЫХ входных
   (df-h1 + ``.tmp/hh_h2_n1_S_oof.npy``): λ→IC таблица == {0.05:0.0983,
   0.075:0.1171, 0.1:0.1353, 0.15:0.1707, 0.2:0.204}.  df-c1 при этом НЕ нужен.

Если ``data/processed/datasets/df-c1-20261225`` отсутствует — раннер работает на
СИНТЕТИЧЕСКОМ клоне (``.tmp/df-c1-synth/``, генератор ``make_synthetic_clone``),
статус ``ready=false`` в отчёте; реальный прогон — той же командой после появления
артефакта.

Запуск (smoke, синтетика clock CPU-детерминизм):
  $env:PYTHONPATH="src;scripts"
  .\\scripts\\run.ps1 scripts/diag/surge_p1_20261225.py --out reports/surge-p1-20261225-smoke-a
Полный (df-c1, GPU):
  .\\scripts\\run.ps1 scripts/diag/surge_p1_20261225.py --out reports/surge-p1-20261225-a
  .\\scripts\\run.ps1 scripts/diag/surge_p1_20261225.py --out reports/surge-p1-20261225-b \\
      --compare reports/surge-p1-20261225-a
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd

from nn_robot.data import hg_d3_cv as cvm
from nn_robot.models import hh_b1_gbdr_rank as b1m
from nn_robot.signal.hg_portfolio_metrics import VAL_END

# ---------------------------------------------------------------------------
# канонические константы (фиксация до вычислений; пре-рег T-20261224-83 + AMEND-3)
# ---------------------------------------------------------------------------
WAVE, TRIAL, AMEND = "P1", "T-20261224-83", "AMEND-3"
PLAN = "PLAN-20261224v"
DS_REAL = ROOT / "data/processed/datasets/df-c1-20261225"
DS_H1 = ROOT / "data/processed/datasets/df-h1-20261220"
S_H2_N1 = ROOT / ".tmp/hh_h2_n1_S_oof.npy"
SYNTH_DIR = ROOT / ".tmp/df-c1-synth"

LAMBDA = 0.10                       # blended score λ (проходная точка IC 0.135)
MIN_NAMES = 20                      # rank_ic (канон P0)
RANK_TARGET = "rank_pct_h8"         # y_rank (обучение rank) и orc (канон P0)
ORC_TARGET = RANK_TARGET
RET24_TARGET = "ret_net_h24"        # таргет IC (R1-определение)

N_FOLDS, PURGE_OWN, EMBARGO_OWN = 8, 8, 24
N_ESTIMATORS = 400                  # заморозка B1 (upper bound)
BOOT_B, BOOT_SEED = 1000, 20261225
DIC_THRESHOLD = 0.01                # AMEND-3: PASS ΔIC >= +0.01
G2_GATE = 0.135                     # гейт волны P1: full IC >= 0.135

# λ→IC таблица канона P0 (surge_d0-20261225, C_frontier) — метод-эталон.
CANON_LAMBDA_TABLE = {0.05: 0.0983, 0.075: 0.1171, 0.10: 0.1353,
                      0.15: 0.1707, 0.20: 0.204}
IC_TOL = 1e-3                       # |ΔIC| допуск RERUN / canon-table
S_TOL = 1e-3                        # max|ΔS| допуск RERUN (GPU)

GROUP_ORDER = ("micro", "cross", "cal")
CFG_BASE = "base"
CFG_FULL = "full"

VAL_END_DATE = pd.Timestamp(VAL_END).normalize().date()


# ---------------------------------------------------------------------------
# IC-метод — дословная копия канона P0 (surge_d0_20261224: _zs/_xrank/rank_ic)
# ---------------------------------------------------------------------------

def _zs(M):
    """Global nan-zscore of a rect matrix (канон P0)."""
    return (M - np.nanmean(M)) / np.nanstd(M)


def _xrank(M):
    """Per-row ранговый процентиль (R1/R2-определение; NaN остаются NaN)."""
    return pd.DataFrame(M).rank(axis=1, pct=True).to_numpy(dtype=np.float32)


def _rank_ic_raw(score, target, min_names: int = MIN_NAMES) -> float:
    """Per-slot ранговый Pearson (канон P0), без округления (для bootstrap)."""
    rs = _xrank(score)
    rt = _xrank(target)
    ok = np.isfinite(rs) & np.isfinite(rt)
    nn = ok.sum(1)
    nz = np.maximum(nn, 1)
    x = np.where(ok, rs, 0).astype(np.float64)
    y = np.where(ok, rt, 0).astype(np.float64)
    dx = np.where(ok, x - (x.sum(1) / nz)[:, None], 0)
    dy = np.where(ok, y - (y.sum(1) / nz)[:, None], 0)
    v = (dx * dy).sum(1) / np.sqrt(np.maximum(
        (dx * dx).sum(1) * (dy * dy).sum(1), 1e-12))
    good = (nn >= int(min_names)) & ((dx * dx).sum(1) > 1e-9) \
        & ((dy * dy).sum(1) > 1e-9)
    return float(np.nanmean(v[good]))


def rank_ic(score, target, min_names: int = MIN_NAMES) -> float:
    """Per-slot ранговый IC (R1-определение), округлённый до 4 знаков (канон)."""
    return round(_rank_ic_raw(score, target, min_names=min_names), 4)


def blend_score(S, orc, lam: float = LAMBDA) -> np.ndarray:
    """z(S) + λ·z(orc), NaN там, где S или orc не финитно (канон P0 R2-метод)."""
    zn = _zs(np.where(np.isfinite(S), S, np.nan))
    zo = _zs(np.where(np.isfinite(orc), orc, np.nan))
    return np.where(np.isfinite(S) & np.isfinite(orc), zn + float(lam) * zo, np.nan)


# ---------------------------------------------------------------------------
# данные (df-c1; read-only; уникальные имена колонок НЕ хардкодятся)
# ---------------------------------------------------------------------------

def _json_read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _manifest_dtype(man: dict, fname: str, default: str) -> np.dtype:
    dtype_s = man.get("files", {}).get(fname, {}).get("dtype")
    return np.dtype(str(dtype_s)) if dtype_s else np.dtype(default)


def load_group(path: Path) -> dict:
    """``group.json`` -> {колонка: группа}.  Принимает и {col: group}, и
    инвертированный {group: [cols]} — нормализация, детерминированно."""
    g = _json_read(path)
    out: dict = {}
    if not isinstance(g, dict):
        raise ValueError(f"group.json: ожидался dict, получили {type(g)}")
    for k, v in g.items():
        if isinstance(v, str) and v in ("base", "micro", "cross", "cal"):
            out[k] = v
        elif isinstance(v, (list, tuple, set)) and k in ("base", "micro", "cross", "cal"):
            for col in v:
                out[str(col)] = k
        else:
            raise ValueError(f"group.json: неоднозначная запись {k!r} -> {v!r}")
    return out


def load_dataset(ds: Path) -> dict:
    """Загрузка df-c1 (или синтетического клона): memmap + index + имена + group.

    Не хардкодим новые колонки: feat_names/group.json — единый источник истины.
    Валидация dtype/shape из manifest (ADR-0046) + no-test-read guard.
    """
    if not (ds / "manifest.json").exists():
        raise FileNotFoundError(f"dataset dir без manifest: {ds}")
    man = _json_read(ds / "manifest.json")
    index = pd.read_parquet(ds / "index.parquet")
    feature_names = list(_json_read(ds / "feature_names.json"))
    target_names = list(_json_read(ds / "target_names.json"))
    group_path = ds / "group.json"
    group = load_group(group_path) if group_path.exists() else {}

    n_obs = int(man.get("N_obs", len(index)))
    if n_obs != len(index):
        raise AssertionError(f"cache N_obs {n_obs} != index rows {len(index)}")
    ft_dtype = _manifest_dtype(man, "features.raw", "float32")
    tg_dtype = _manifest_dtype(man, "targets.raw", "float32")
    X = np.memmap(ds / "features.raw", dtype=ft_dtype, mode="r",
                  shape=(n_obs, len(feature_names)))
    Y = np.memmap(ds / "targets.raw", dtype=tg_dtype, mode="r",
                  shape=(n_obs, len(target_names)))

    required = {"secid", "day", "hour", "slot_row", "name_col", "split"}
    if not required <= set(index.columns):
        raise AssertionError(
            f"index.parquet: не хватает канонических колонок "
            f"(нужны {sorted(required)}, есть {sorted(index.columns)})")

    day_max = pd.Timestamp(index["day"].max()).date()
    if day_max > VAL_END_DATE:
        raise AssertionError(
            f"index содержит день {day_max} > VAL_END {VAL_END_DATE}: "
            "`test` читать запрещено")

    slot_row = index["slot_row"].to_numpy(dtype=np.int64)
    name_col = index["name_col"].to_numpy(dtype=np.int64)
    n_slots = int(slot_row.max()) + 1
    m_names = int(name_col.max()) + 1
    ti = {tn: i for i, tn in enumerate(target_names)}

    def _mat(tkey):
        M = np.full((n_slots, m_names), np.nan)
        M[slot_row, name_col] = np.asarray(Y[:, ti[tkey]], dtype=np.float64)
        return M

    orc = _mat(ORC_TARGET)
    ret24 = _mat(RET24_TARGET)
    y_rank = np.asarray(Y[:, ti[RANK_TARGET]], dtype=np.float32)
    return {
        "ds": Path(ds).name, "manifest": man, "index": index,
        "feature_names": feature_names, "target_names": target_names,
        "group": group, "X": X, "Y": Y, "slot_row": slot_row,
        "name_col": name_col, "n_slots": n_slots, "m_names": m_names,
        "orc": orc, "ret24": ret24, "y_rank": y_rank,
    }


def config_indices(feature_names: list, group: dict) -> dict:
    """Конфиги -> упорядоченные индексы колонок (base/+/full).

    base = group=='base'; +Gx = base + группа; full = base + micro+cross+cal.
    Детерминированно (порядок feature_names); группа в group.json отсутствует →
    пустая (конфиг ≡ base).
    """
    idx_by_group: dict = {}
    for i, col in enumerate(feature_names):
        idx_by_group.setdefault(group.get(col, "other"), []).append(i)
    base = list(idx_by_group.get("base", []))
    if not base:
        raise ValueError("group.json: нет колонок группы 'base'")
    configs: dict = {"base": list(base)}
    for g in GROUP_ORDER:
        configs[f"+{g}"] = list(base) + list(idx_by_group.get(g, []))
    configs[CFG_FULL] = (list(base)
                         + idx_by_group.get("micro", [])
                         + idx_by_group.get("cross", [])
                         + idx_by_group.get("cal", []))
    counts = {k: len(v) for k, v in configs.items()}
    dup = counts[CFG_FULL] != len(set(configs[CFG_FULL]))
    if dup:
        raise AssertionError("full: дубли колонок (group.json пересечения)")
    return configs


# ---------------------------------------------------------------------------
# CV + GBDT-rank (протокол AMEND-3)
# ---------------------------------------------------------------------------

def make_folds(index: pd.DataFrame) -> tuple:
    """Relabel split->train (как H2: OOF покрывает train+val ≤ VAL_END) и фолды."""
    idx2 = index.copy()
    idx2["split"] = "train"
    folds = cvm.cv_folds(idx2, n_folds=N_FOLDS, purge_own=PURGE_OWN,
                         embargo_own=EMBARGO_OWN)
    trained = [f for f in folds if f["fold"] > 0]
    if not trained:
        raise AssertionError("нет train-фолдов (fold 0 warm-up)")
    return folds, trained


def slot_fold_map(slot_row, trained) -> np.ndarray:
    """(n_slots,) int8 — fold каждого слота по eval-маскам (-1 = нет OOF)."""
    n_slots = int(slot_row.max()) + 1
    sf = np.full(n_slots, -1, dtype=np.int8)
    for f in trained:
        rows = np.flatnonzero(f["eval_mask"])
        sf[slot_row[rows]] = int(f["fold"])
    return sf


def run_config_cv(Xmem, feat_idx, y_rank, slot_row, trained, *,
                  n_estimators: int = N_ESTIMATORS, engine: str = "auto",
                  device: str = "cpu") -> tuple:
    """OOF-скор GBDT L2-rank по конфигу колонок (purged WFCV 8).

    Impute: median по train-фолду, standardize=False (GBDT-путь H2) — НЕ
    стандартизуем (rank-деревья инвариантны к монотонным сдвигам/масштабам).
    Только обучаемые фолды (fold 0 warm-up → NaN в его слотах).
    """
    Xc = np.asarray(Xmem[:, feat_idx], dtype=np.float32).copy()  # N x Fc
    oof = np.full(len(Xc), np.nan, dtype=np.float32)
    meta = {}
    t0 = time.time()
    for f in trained:
        trm = f["train_mask"] & np.isfinite(y_rank)
        evm = f["eval_mask"]
        stats = cvm.fold_stats(Xc, trm)
        Xp = cvm.impute(Xc, stats, standardize=False)
        scores, mt = b1m.fit_predict_gbdt_rank(
            Xp[trm], y_rank[trm], slot_row[trm], Xp[evm],
            n_estimators=n_estimators, seed=0, engine=engine, device=device)
        oof[evm] = scores
        ft = time.time() - t0
        meta_ = {"engine": mt["engine"], "device": mt["device"],
                 "n_fit": int(mt["n_fit"]), "groups": int(mt["groups"]),
                 "n_est": int(mt["n_est"])}
        meta = {k: meta_[k] for k in ("engine", "device", "n_fit", "groups", "n_est")}
    return oof, meta, (time.time() - t0)


def build_S(oof, slot_row, name_col, n_slots, m_names) -> np.ndarray:
    return b1m.build_oof_score_matrix(oof, slot_row, name_col, n_slots, m_names)


# ---------------------------------------------------------------------------
# IC + парный bootstrap
# ---------------------------------------------------------------------------

def fold_ics(blend, ret24, slot_fold, trained) -> dict:
    """Покрытое по фолдам IC (raw) — для парного bootstrap.

    Тот же глобальный blend (z по полной S), маска слоёв фолда наружу — сумма
    per-fold согласована с общим IC (rank_ic по blend).
    """
    out = {}
    for f in trained:
        fold = int(f["fold"])
        Bf = blend.copy()
        Bf[slot_fold != fold, :] = np.nan
        out[fold] = _rank_ic_raw(Bf, ret24)
    return out


def paired_bootstrap(base_fold_ic, x_fold_ic, *, B: int = BOOT_B,
                     seed: int = BOOT_SEED) -> dict:
    """Парный bootstrap фолдов: ΔIC = IC(X) − IC(base), CI 2.5–97.5 %."""
    folds = sorted(base_fold_ic)
    d = np.array([x_fold_ic[fb] - base_fold_ic[fb] for fb in folds], dtype=np.float64)
    d = d[np.isfinite(d)]
    if len(d) == 0:
        return {"delta_ic": 0.0, "ci_lo": 0.0, "ci_hi": 0.0, "prop_pos": 0.0,
                "n_folds_used": 0}
    rng = np.random.default_rng(int(seed))
    nf = len(d)
    draws = rng.integers(0, nf, size=(int(B), nf))
    means = d[draws].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {
        "delta_ic": round(float(d.mean()), 4),
        "ci_lo": round(float(lo), 4),
        "ci_hi": round(float(hi), 4),
        "prop_pos": round(float((means > 0.0).mean()), 4),
        "n_folds_used": int(nf),
    }


EW = "\u2205"   # "∉"


def group_verdict(row: dict) -> str:
    ci_excl = row["ci_lo"] > 0.0 or row["ci_hi"] < 0.0
    if row["delta_ic"] >= DIC_THRESHOLD and ci_excl:
        return "PASS"
    if row["delta_ic"] < DIC_THRESHOLD:
        return "DROP"
    return "FAIL_CI"


# ---------------------------------------------------------------------------
# сверка с каноном P0 (λ→IC таблица) на реальных входных df-h1 + H2-n1 S
# ---------------------------------------------------------------------------

def verify_canon_ic_table() -> dict:
    """Метод-сверка: моя rank_ic на РЕАЛЬНЫХ входных канона P0.

    S = H2 n1 OOF, orc=rank_pct_h8, ret24=ret_net_h24 из df-h1.  df-c1 НЕ нужен.
    """
    S = np.load(S_H2_N1)
    data = load_dataset(DS_H1)
    if data["n_slots"] != S.shape[0] or data["m_names"] != S.shape[1]:
        raise AssertionError("S H2-n1 размер != df-h1 panel")
    rows = []
    ok_all = True
    for lam, ic_exp in CANON_LAMBDA_TABLE.items():
        b = blend_score(S, data["orc"], lam=lam)
        ic = rank_ic(b, data["ret24"])
        same = abs(ic - ic_exp) <= IC_TOL
        ok_all = ok_all and same
        rows.append({"lambda": lam, "ic_exp": ic_exp, "ic_measured": ic,
                     "pass": bool(same)})
    return {"source": "df-h1 + .tmp/hh_h2_n1_S_oof.npy",
            "method": "rank_ic(z(S)+λ·z(orc), ret24) — копия канона P0",
            "rows": rows, "overall": "PASS" if ok_all else "MISMATCH"}


# ---------------------------------------------------------------------------
# синтетический клон df-c1 (только для READY=false smoke; НЕ на место артефакта)
# ---------------------------------------------------------------------------

BASE_FEATURES_H1 = _json_read(DS_H1 / "feature_names.json")  # 62 канона
TARGET_NAMES_H1 = _json_read(DS_H1 / "target_names.json")    # 12 таргетов
NEW_FEATURES = {
    "micro": ["x_micro_1", "x_micro_2"],
    "cross": ["x_cross_1", "x_cross_2"],
    "cal": ["x_cal_1", "x_cal_2"],
}
N_NEW_FEATURES = sum(len(v) for v in NEW_FEATURES.values())


def make_synthetic_clone(out: Path, *, n_names: int = 24, n_days: int = 64,
                         hours=(10, 11, 12, 13), seed: int = 42) -> Path:
    """Генератор синтетического df-c1-клона (детерминированный; механизм-демо).

    Плантация: ``ret_net_h24`` — per-slot сигнал; ``rank_pct_h8`` — ранговый
    прокси того же сигнала (сильно коррелирован) → orc информативен.
    Признаки base — слабый сигнал + шум; micro — сильный сигнал (демо ΔIC>0);
    cross/cal — чистый шум (демо DROP).  Это НЕ реальный результат.
    ``n_days=64`` (8 фолдов × ~8 дней × 4 часа = ~32 own-бара на имя в блоке) —
    чтобы embargo_own=24 не вычистил целые eval-блоки (cf. cv_folds).
    """
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    day0 = pd.Timestamp("2024-01-02")
    days = [day0 + pd.Timedelta(days=d) for d in range(n_days)]

    rows = []
    feat_rows_all = []
    tgt_cols = {t: [] for t in TARGET_NAMES_H1}
    names = [f"N{i:02d}" for i in range(n_names)]
    n_slots = n_days * len(hours)

    # pass 1 — per-slot (day, hour) латентный ret-сигнал и ранговые прокси.
    # (rng-порядок детерминирован; слот = (day, hour), slot_row = id слота).
    slot_u, slot_r = {}, {}
    slot_id = {}
    for di, d in enumerate(days):
        for hh in hours:
            lat = rng.normal(size=n_names)                  # per-name latent
            u = 0.8 * lat + 0.2 * rng.normal(size=n_names)  # ret24-сигнал слота
            u4 = 0.4 * u + 0.6 * rng.normal(size=n_names)   # ret8/ret4 прокси
            u24 = 0.8 * u + 0.2 * rng.normal(size=n_names)
            slot_u[(di, hh)] = u
            slot_r[(di, hh)] = (
                1 + np.searchsorted(np.sort(u), u),
                1 + np.searchsorted(np.sort(u4), u4),
                1 + np.searchsorted(np.sort(u24), u24))
            slot_id[(di, hh)] = di * len(hours) + hours.index(hh)

    # pass 2 — rows в КАНОНИЧЕСКОМ (name, day, hour)-порядке (own_positions).
    for j, nm in enumerate(names):
        for di, d in enumerate(days):
            for hh in hours:
                slot = slot_id[(di, hh)]
                u = slot_u[(di, hh)]
                r8, r4, r24 = slot_r[(di, hh)]
                val = u[j]
                ret24 = val
                ret8 = 0.6 * val + 0.4 * rng.normal()
                ret4 = 0.4 * val + 0.6 * rng.normal()
                ret1 = 0.2 * val + 0.8 * rng.normal()
                split = "train" if di < int(n_days * 0.85) else "val"
                rows.append((nm, d, hh, slot, j, split))
                fr = rng.normal(size=len(BASE_FEATURES_H1) + N_NEW_FEATURES)
                fr[0] = 0.25 * val + rng.normal()           # слабый сигнал base
                fr[1] = 0.15 * val + rng.normal()
                fr[len(BASE_FEATURES_H1) + 0] = 0.9 * val + 0.2 * rng.normal()  # микро
                fr[len(BASE_FEATURES_H1) + 1] = 0.7 * val + 0.3 * rng.normal()
                fr[len(BASE_FEATURES_H1) + 2] = rng.normal()  # кросс/кал — шум
                fr[len(BASE_FEATURES_H1) + 3] = rng.normal()
                fr[len(BASE_FEATURES_H1) + 4] = rng.normal()
                fr[len(BASE_FEATURES_H1) + 5] = rng.normal()
                feat_rows_all.append(fr)
                tgt_cols["ret_net_h1"].append(ret1)
                tgt_cols["ret_net_h4"].append(ret4)
                tgt_cols["ret_net_h8"].append(ret8)
                tgt_cols["ret_net_h24"].append(ret24)
                tgt_cols["barrier_outcome_8"].append(1.0 if ret8 > 0.02 else 0.0)
                tgt_cols["barrier_outcome_24"].append(
                    2.0 if ret24 > 0.04 else (0.0 if ret24 < 0 else 1.0))
                tgt_cols["tp_before_sl_8"].append(1.0 if ret8 > 0.0 else 0.0)
                tgt_cols["magnitude_8"].append(1.0 if abs(ret8) > 0.01 else 0.0)
                tgt_cols["meta_8"].append(1.0 if ret8 > 0.0 else 0.0)
                tgt_cols["rank_pct_h8"].append((r8[j] - 0.5) / n_names)
                tgt_cols["rank_pct_h4"].append((r4[j] - 0.5) / n_names)
                tgt_cols["rank_pct_h24"].append((r24[j] - 0.5) / n_names)

    index = pd.DataFrame(rows, columns=["secid", "day", "hour", "slot_row",
                                        "name_col", "split"])
    index["hour"] = index["hour"].astype("int16")
    X = np.asarray(feat_rows_all, dtype=np.float32)
    Y = np.asarray([tgt_cols[t] for t in TARGET_NAMES_H1], dtype=np.float32).T

    all_names = list(BASE_FEATURES_H1) + sum(NEW_FEATURES.values(), [])
    group = {}
    for col in BASE_FEATURES_H1:
        group[col] = "base"
    for g, cols in NEW_FEATURES.items():
        for col in cols:
            group[col] = g

    np.memmap(out / "features.raw", dtype=np.float32, mode="w+",
              shape=X.shape)[:] = X
    np.memmap(out / "targets.raw", dtype=np.float32, mode="w+",
              shape=Y.shape)[:] = Y
    index.to_parquet(out / "index.parquet")
    (out / "feature_names.json").write_text(
        json.dumps(all_names, ensure_ascii=False), encoding="utf-8")
    (out / "target_names.json").write_text(
        json.dumps(TARGET_NAMES_H1, ensure_ascii=False), encoding="utf-8")
    (out / "group.json").write_text(
        json.dumps(dict(sorted(group.items())), ensure_ascii=False),
        encoding="utf-8")

    def _sha(p):
        return hashlib.sha256(p.read_bytes()).hexdigest()

    man = {
        "dataset": "df-c1-synth", "wave": WAVE, "pre_reg": TRIAL,
        "git_sha": "synthetic", "val_end": str(VAL_END_DATE),
        "N_obs": int(len(index)), "n_names": int(n_names),
        "n_slots": int(n_slots), "synthetic": True,
        "params": {"n_features": int(X.shape[1]), "n_targets": int(Y.shape[1]),
                   "base_features": int(len(BASE_FEATURES_H1)),
                   "new_groups": {k: len(v) for k, v in NEW_FEATURES.items()}},
        "files": {
            "features.raw": {"sha256": _sha(out / "features.raw"),
                             "size_bytes": X.nbytes, "dtype": "float32",
                             "shape": list(X.shape)},
            "targets.raw": {"sha256": _sha(out / "targets.raw"),
                            "size_bytes": Y.nbytes, "dtype": "float32",
                            "shape": list(Y.shape)},
            "index.parquet": {"sha256": _sha(out / "index.parquet"),
                              "size_bytes": (out / "index.parquet").stat().st_size},
            "feature_names.json": {"sha256": _sha(out / "feature_names.json"),
                                   "size_bytes": (out / "feature_names.json").stat().st_size},
            "target_names.json": {"sha256": _sha(out / "target_names.json"),
                                  "size_bytes": (out / "target_names.json").stat().st_size},
        },
        "shape": {"features": list(X.shape), "targets": list(Y.shape)},
        "schema": {"row_axis": "synthetic clone df-c1 (smoke)",
                   "index_columns": ["secid", "day", "hour", "slot_row",
                                     "name_col", "split"]},
        "caveats": ["SYNTHETIC: механизм-демо (плантация сигнала), не результат"],
    }
    (out / "manifest.json").write_text(
        json.dumps(man, ensure_ascii=False, indent=2), encoding="utf-8")
    return out


# ---------------------------------------------------------------------------
# сборка отчёта
# ---------------------------------------------------------------------------

def _payload(report: dict) -> tuple:
    keys = [k for k in report if k not in (
        "generated_utc", "elapsed_s", "elapsed_note", "fit_time_s", "rerun")]
    payload = {k: report[k] for k in keys}
    if isinstance(payload.get("run"), dict):
        # run.json — детерминированная часть (без run_id/тайминга), чтобы
        # payload двух RERUN-процессов (--out ...-a / ...-b) был побайтово равен.
        payload["run"] = {k: v for k, v in payload["run"].items()
                          if k not in ("run_id", "fit_time_s")}
    sha = hashlib.sha256(
        json.dumps(payload, sort_keys=True, ensure_ascii=False)
        .encode("utf-8")).hexdigest()
    return payload, sha


def write_reports(report: dict, out_stem: Path) -> None:
    payload, sha = _payload(report)
    report["payload_sha256"] = sha
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    (out_stem.parent / f"{out_stem.name}.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_stem.parent / f"{out_stem.name}.payload.json").write_text(
        json.dumps(payload, sort_keys=True, ensure_ascii=False, indent=2),
        encoding="utf-8")


def build_md(report: dict, out_stem: Path, ready: bool) -> None:
    L = []
    L.append(f"# SURGE P1 — абляции ΔIC групп df-c1 ({TRIAL}, {AMEND})")
    L.append("")
    L.append(f"- **Ready:** `{str(ready).lower()}` — {report['dataset']}")
    L.append(f"- **payload_sha256:** `{report['payload_sha256']}`")
    L.append(f"- **generated_utc:** {report['generated_utc']} · **elapsed_s:** "
             f"{report['elapsed_s']}")
    L.append("")
    L.append("## Параметры (пре-рег, заморожены)")
    L.append("")
    L.append("| параметр | значение |")
    L.append("|---|---|")
    prm = report["params"]
    for k in sorted(prm):
        L.append(f"| {k} | {json.dumps(prm[k], ensure_ascii=False)} |")
    L.append("")
    L.append("## Конфиги (колонки из group.json — единый источник истины)")
    L.append("")
    L.append("| конфиг | колонок | состав |")
    L.append("|---|---|---|")
    for k, v in report["configs"].items():
        grp = v.get("groups", [])
        L.append(f"| {k} | {v['n_cols']} | {', '.join(grp) if grp else 'base(62)'} |")
    L.append("")
    L.append("## IC конфигов + парный bootstrap (B=1000, seed=20261225)")
    L.append("")
    L.append("| конфиг | IC | ΔIC | CI 2.5–97.5 % | CI∌0 | вердикт |")
    L.append("|---|---:|---:|---|---|---|")
    for k, v in report["ic_table"].items():
        if k == report["base_cfg"]:
            L.append(f"| **{k}** | **{v['ic']}** | — | — | — | base |")
        else:
            row = v["bootstrap"]
            ci_excl = row["ci_lo"] > 0.0 or row["ci_hi"] < 0.0
            L.append(f"| {k} | {v['ic']} | **{row['delta_ic']}** | "
                     f"[{row['ci_lo']}, {row['ci_hi']}] | {ci_excl} | "
                     f"{v['verdict']} |")
    L.append("")
    L.append(f"- **selected = base + PASS-группы:** {report['selected']} "
             f"(группы ΔIC<{DIC_THRESHOLD} отброшены)")
    L.append(f"- **Гейт G2 (full blended IC ≥ {G2_GATE}):** {report['gate_g2']}")
    if report.get("canon_table"):
        ct = report["canon_table"]
        L.append("")
        L.append("## Сверка метода с каноном P0 (λ→IC таблица, df-h1 + H2-n1 S)")
        L.append("")
        L.append("| λ | ожид. | измер. | pass |")
        L.append("|---|---:|---:|---|")
        for r in ct["rows"]:
            L.append(f"| {r['lambda']} | {r['ic_exp']} | {r['ic_measured']} "
                     f"| {r['pass']} |")
        L.append(f"- overall: **{ct['overall']}**")
    L.append("")
    L.append(f"- **Run.json (device + fit_time):** "
             f"{json.dumps(report['run'], ensure_ascii=False)}")
    L.append("- **Reproduce:** `$env:PYTHONPATH=\\\"src;scripts\\\"; "
             ".\\\\scripts\\\\run.ps1 scripts/diag/surge_p1_20261225.py "
             f"--out reports/{out_stem.name}` (+ `--compare` <другое-stem> для RERUN)")
    (out_stem.parent / f"{out_stem.name}.md").write_text("\n".join(L) + "\n",
                                                         encoding="utf-8")


def run_ablation(data: dict, *, engine: str, device: str,
                 n_estimators: int) -> dict:
    """Полный протокол ΔIC для загруженного датасета."""
    Xmem = np.asarray(data["X"], dtype=np.float32)
    slot_row, name_col = data["slot_row"], data["name_col"]
    n_slots, m_names = data["n_slots"], data["m_names"]
    orc, ret24 = data["orc"], data["ret24"]
    y_rank = data["y_rank"]
    fn = data["feature_names"]

    folds, trained = make_folds(data["index"])
    slot_fold = slot_fold_map(slot_row, trained)

    configs = config_indices(fn, data["group"])

    Ss, bl, metas, fits = {}, {}, {}, {}
    for cfg, idx in configs.items():
        oof, meta, fit_t = run_config_cv(
            Xmem, idx, y_rank, slot_row, trained,
            n_estimators=n_estimators, engine=engine, device=device)
        Ss[cfg] = build_S(oof, slot_row, name_col, n_slots, m_names)
        bl[cfg] = blend_score(Ss[cfg], orc, lam=LAMBDA)
        fits[cfg] = fit_t
        metas[cfg] = meta

    ret24f = np.asarray(ret24, dtype=np.float64)
    ic_table, fold_ics_map = {}, {}
    for cfg in configs:
        ic_table[cfg] = {"ic": rank_ic(bl[cfg], ret24f),
                         "n_finite_S": int(np.isfinite(Ss[cfg]).sum())}
        fold_ics_map[cfg] = fold_ics(bl[cfg], ret24f, slot_fold, trained)

    group_cfgs = [f"+{g}" for g in GROUP_ORDER]
    base_cfg = CFG_BASE
    for cfg in configs:
        if cfg == base_cfg:
            ic_table[cfg]["verdict"] = "base"
            ic_table[cfg]["bootstrap"] = None
            continue
        boot = paired_bootstrap(fold_ics_map[base_cfg], fold_ics_map[cfg])
        ic_table[cfg]["bootstrap"] = boot
        if cfg == CFG_FULL:
            ic_table[cfg]["verdict"] = "full"   # гейт-таргет, не группа
        else:
            ic_table[cfg]["verdict"] = group_verdict(boot)

    kept = [cfg for cfg in group_cfgs
            if ic_table[cfg]["verdict"] == "PASS"]
    selected = [base_cfg] + kept
    selected_ic = ic_table[CFG_FULL]["ic"]
    gate_pass = selected_ic >= G2_GATE

    config_info = {}
    for cfg, idx in configs.items():
        cols = [fn[i] for i in idx]
        grps = sorted({data["group"].get(c, "other") for c in cols})
        config_info[cfg] = {"n_cols": int(len(idx)), "groups": grps,
                            "col_names": cols}

    return {
        "dataset": data["ds"], "n_obs": int(len(data["index"])),
        "n_slots": n_slots, "m_names": m_names,
        "configs": config_info, "ic_table": ic_table,
        "base_cfg": base_cfg,
        "models": metas, "fit_time_s": {k: round(v, 1) for k, v in fits.items()},
        "selected": selected,
        "selected_ic": selected_ic,
        "gate_g2": {"threshold": G2_GATE, "full_ic": selected_ic,
                    "pass": bool(gate_pass)},
        "discarded": [cfg for cfg in group_cfgs
                      if ic_table[cfg]["verdict"] in ("DROP", "FAIL_CI")],
        "S": Ss,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="SURGE P1 — абляции ΔIC df-c1")
    ap.add_argument("--out", default=str(ROOT / "reports/surge-p1-20261225-a"))
    ap.add_argument("--dataset", default=None,
                    help="путь к df-c1 (по умолчанию data/processed/datasets/df-c1-20261225)")
    ap.add_argument("--synthetic", action="store_true",
                    help="принудительно использовать синтетический клон (.tmp/df-c1-synth)")
    ap.add_argument("--synthetic-dir", default=str(SYNTH_DIR))
    ap.add_argument("--n-est", type=int, default=N_ESTIMATORS)
    ap.add_argument("--engine", default="auto",
                    help="'auto' (GPU fail-fast) | 'lightgbm' | 'xgboost'")
    ap.add_argument("--device", default=None,
                    help="'gpu' (fail-fast) | 'cpu' (явно); default: gpu если df-c1 есть, иначе cpu")
    ap.add_argument("--compare", default=None,
                    help="другое out-stem для RERUN-сверки (канон == RERUN)")
    ap.add_argument("--verify-canon-table", action="store_true",
                    help="сверка λ→IC таблицы с каноном P0 на df-h1 + H2-n1 S")
    args = ap.parse_args(argv)
    out_stem = Path(args.out)
    t0 = time.time()

    canon_ver = None
    if args.verify_canon_table:
        canon_ver = verify_canon_ic_table()

    # ---- выбор датасета: явный --dataset | принудительный клон | df-c1 по умолчанию
    if args.dataset:
        ds = Path(args.dataset)          # явный путь (реальный или клон)
    elif args.synthetic:
        ds = Path(args.synthetic_dir)    # принудительно синтетика
    else:
        ds = DS_REAL if (DS_REAL / "manifest.json").exists() else SYNTH_DIR
    ready = bool(ds == DS_REAL and (ds / "manifest.json").exists())
    if ds == SYNTH_DIR:
        # синтетический клон — всегда свежий (scratch; READY=false);
        # df-c1-артефакт мы никогда не создаём (только чтение).
        make_synthetic_clone(ds)
    elif not (ds / "manifest.json").exists():
        raise FileNotFoundError(f"dataset отсутствует: {ds}")

    device = args.device or ("gpu" if ready else "cpu")
    if device not in ("gpu", "cpu"):
        raise ValueError(f"bad device {device}")
    # fail-fast GPU проверка (иначе тихий CPU)
    if device == "gpu":
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("device='gpu' запрошен, но CUDA недоступна (RULES 6)")

    data = load_dataset(ds)
    ab = run_ablation(data, engine=args.engine, device=device,
                      n_estimators=args.n_est)
    Ss = ab.pop("S")  # в отчёт не идут; сохраняются в .S.npz

    run = {
        "run_id": out_stem.name, "wave": WAVE, "trial": TRIAL,
        "dataset": data["ds"], "ready": bool(ready), "synthetic": bool(not ready),
        "device": device,
        "engine": {k: v.get("engine") for k, v in ab["models"].items()},
        "n_estimators": int(args.n_est), "seed": 0,
        "fit_time_s": ab["fit_time_s"],
        "impute": "fold-train median (standardize=False) — GBDT-путь H2",
        "y_rank_target": RANK_TARGET,
        "bootstrap": {"B": BOOT_B, "seed": BOOT_SEED, "dIC_threshold": DIC_THRESHOLD},
    }
    report = {
        "plan": PLAN, "wave": WAVE, "trial": TRIAL, "amend": AMEND,
        "ready": bool(ready), "dataset": data["ds"],
        "generated_utc": pd.Timestamp.now(tz="UTC").isoformat(),
        "elapsed_s": round(time.time() - t0, 1),
        "input_sha": {f: data["manifest"]["files"][f]["sha256"]
                      for f in data["manifest"].get("files", {})},
        "params": {
            "lambda": LAMBDA, "min_names": MIN_NAMES, "orc": ORC_TARGET,
            "ret24": RET24_TARGET, "n_folds": N_FOLDS, "purge_own": PURGE_OWN,
            "embargo_own": EMBARGO_OWN, "n_estimators": int(args.n_est),
            "bootstrap_B": BOOT_B, "bootstrap_seed": BOOT_SEED,
            "dIC_threshold": DIC_THRESHOLD, "g2_gate": G2_GATE,
            "engine": args.engine, "device": device,
        },
        "configs": ab["configs"],
        "ic_table": {k: {kk: vv for kk, vv in v.items()
                         if kk not in ("col_names", "n_finite_S")}
                     for k, v in ab["ic_table"].items()},
        "base_cfg": ab["base_cfg"],
        "selected": ab["selected"], "selected_ic": ab["selected_ic"],
        "gate_g2": ab["gate_g2"], "discarded": ab["discarded"],
        "models": ab["models"], "fit_time_s": ab["fit_time_s"],
        "canon_table": canon_ver,
        "run": run,
        "elapsed_note": "CPU разрешён только если суммарно <=2 ч; иначе GPU (XGB-CUDA)",
    }
    if args.compare:
        other = Path(args.compare)
        report["rerun"] = compare_runs(Ss, other, report["ic_table"])

    write_reports(report, out_stem)
    np.savez(out_stem.parent / f"{out_stem.name}.S.npz",
             **{k: v for k, v in Ss.items()})
    build_md(report, out_stem, ready)

    print(json.dumps({
        "payload_sha256": report["payload_sha256"],
        "ready": bool(ready), "dataset": data["ds"],
        "ic": {k: v["ic"] for k, v in ab["ic_table"].items()},
        "selected": ab["selected"], "gate_g2": ab["gate_g2"]["pass"],
        "discarded": ab["discarded"],
        "canon_table": (canon_ver or {}).get("overall"),
        "device": device, "fit_time_s": ab["fit_time_s"],
    }, ensure_ascii=False))
    return 0


def compare_runs(Ss, other_stem: Path, ic_table: dict) -> dict:
    """RERUN-сверка: побайтово (CPU) либо до tolerance (GPU)."""
    oS = np.load(other_stem.parent / f"{other_stem.name}.S.npz")
    orep = json.loads((other_stem.parent / f"{other_stem.name}.json").read_text(
        encoding="utf-8"))
    diffs = {}
    byte_equal_all = True
    tol_equal_all = True
    for k, S in Ss.items():
        if k not in oS:
            diffs[k] = {"missing": True}
            byte_equal_all = tol_equal_all = False
            continue
        d = np.nanmax(np.abs(np.nan_to_num(np.asarray(S, dtype=np.float64))
                             - np.nan_to_num(np.asarray(oS[k], dtype=np.float64))))
        same = np.array_equal(np.nan_to_num(S), np.nan_to_num(oS[k]))
        diffs[k] = {"max_abs_S_diff": float(d), "byte_equal": bool(same),
                    "TOL": S_TOL}
        byte_equal_all = byte_equal_all and bool(same)
        tol_equal_all = tol_equal_all and float(d) <= S_TOL
    ic_diffs = {}
    for k, v in ic_table.items():
        o = orep["ic_table"].get(k, {})
        if isinstance(o, dict) and "ic" in o:
            ic_diffs[k] = {"ic_meas": v["ic"], "ic_other": o["ic"],
                           "diff": round(v["ic"] - o["ic"], 4)}
    payload_eq = None
    return {
        "other": str(other_stem),
        "byte_equal": bool(byte_equal_all),
        "up_to_tolerance": bool(tol_equal_all),
        "per_config": diffs,
        "ic_diffs": ic_diffs,
        "note": "payload_sha256 сравните: report.payload_sha256 обоих файлов "
                "(байтовое равенство — на CPU; GPU — до tolerance)",
    }


if __name__ == "__main__":
    raise SystemExit(main())
