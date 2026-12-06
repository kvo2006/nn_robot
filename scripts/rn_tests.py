"""TASK-B: тестовый harness для риск-нейтральной вероятности ``q_rn`` (W3, T-20261206-03).

Pre-registration: ``docs/experiments/TRIALS.md`` T-20261206-03 + ``docs/research/
PLAN-20261206-lift-program.md`` §3 (метод зафиксирован ДО прогона). Harness только
измеряет: (a) калибровку ``q_rn_long`` vs ``y_long`` на val (децили + Brier skill +
наклон), (b) премию ``y - q_rn`` по сторонам/семействам/режимам (диагностика),
(4) сокращённый W2-гейт ``q_rn_ratio`` как side-фичу, и формирует subprocess-вызов
verbatim W1-гейта ``w1_lift_harness.py`` (c).

Правила честности (RULES §9 / ADR-0017 amend):
- test (day > 2025-09-26) НЕ читается никаким анализом; только assert «не используется»
  и счётная сводка в отчёте. Гейты — на val (и train+val для диагностики (b)).
- Никакой сети, GPU; детерминизм: фиксированный seed (внутри-дневной null (4): 20261206).
- (c) вызывается как subprocess с точной CLI-формой verbatim; ``--dry-run`` печатает
  формы без блока и без запуска.

Блок-вход (строит TASK-A): (contract_id str, day datetime64[ns], q_rn_long, q_rn_short,
q_rn_ratio), 12 940 строк; схема как ``data/processed/features_v4/O/v1/o.parquet``.
Метки: long ``data/processed/labels_v2/RUN-20261203-W02lab-1/long``,
short ``data/processed/labels_v2/RUN-20261203-W03lab-short/short`` (per-contract
parquet, конкатенация детерминированным sorted glob; ключи contract_id+day).

Запуск:
    .\\scripts\\run.ps1 scripts\\rn_tests.py --block <rn.parquet> --run-id <rid> [--dry-run]
Пишет: ``reports/rn-tests-<rid>.json`` / ``.md`` + манифест ``reports/rn-tests-<rid>.manifest.json``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from nn_robot.data.transport import repo_git_sha, sha256_file

ROOT = Path(__file__).resolve().parents[1]

# --- pre-registered константы (TRIALS T-20261206-03 / PLAN-20261206 §3) -----------
TRAIN_END = pd.Timestamp("2024-07-26")     # train: day <= TRAIN_END
VAL_END = pd.Timestamp("2025-09-26")       # val: TRAIN_END < day <= VAL_END; дальше test
SEED_RATIO = 20261206                      # seed внутри-дневного null (4)
N_PERM_RATIO = 999                         # (4): внутри-дневные перестановки q_rn_ratio
ACC_MIN = 0.60                             # (4): гейт accuracy >= 0.60
P_MAX = 0.05                               # (4): гейт p <= 0.05
BLOCK_COLS = ("contract_id", "day", "q_rn_long", "q_rn_short", "q_rn_ratio")

W1_BLOCK_NAME = "RN"
W1_FRONT = ROOT / "data" / "reference" / "front_v2" / "RUN-20261201-062645-b199927" \
    / "front_calendar.parquet"
W1_FAMILIES = ROOT / "configs" / "contract_families.yaml"
LABELS_LONG = ROOT / "data" / "processed" / "labels_v2" / "RUN-20261203-W02lab-1" / "long"
LABELS_SHORT = ROOT / "data" / "processed" / "labels_v2" / "RUN-20261203-W03lab-short" / "short"
OUT_DIR_DEFAULT = ROOT / "reports"

# w1_lift_harness.py блок-нейм whitelist (---- контракт harness'а, НЕ менять здесь ----)
W1_ALLOWED_BLOCK_NAMES = ("S", "K", "B", "V", "O", "Q", "M", "W", "I5", "RN")


# ---------------------------------------------------------------------------
# Чистые функции (юнит-тестируются; никакого I/O)
# ---------------------------------------------------------------------------

def _dt_ns(series: pd.Series) -> np.ndarray:
    """Торгово-дневная нормализация до datetime64[ns] (как w1_lift_harness._dt_ns)."""
    idx = pd.DatetimeIndex(pd.to_datetime(series))
    if idx.tz is not None:
        idx = idx.tz_convert("UTC").tz_localize(None)
    return idx.normalize().to_numpy(dtype="datetime64[ns]")


def segment_masks(day: np.ndarray):
    """Маски по дню: train/val/test (test не используется анализами — см. assert)."""
    d = np.asarray(day, dtype="datetime64[ns]")
    train = d <= np.datetime64(TRAIN_END, "ns")
    val = (d > np.datetime64(TRAIN_END, "ns")) & (d <= np.datetime64(VAL_END, "ns"))
    test = d > np.datetime64(VAL_END, "ns")
    # инвариант: дизъюнктны и полны
    assert not (train & val).any() and not (train & test).any() and not (val & test).any()
    assert (train | val | test).all()
    return train, val, test


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95 % Wilson score interval для биномиальной доли (k успехов из n)."""
    if n <= 0:
        raise ValueError(f"wilson_ci: n must be > 0, got {n}")
    if not (0 <= k <= n):
        raise ValueError(f"wilson_ci: 0 <= k <= n required, got k={k}, n={n}")
    p = float(k) / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * np.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n)) / denom
    return float(center - half), float(center + half)


def calibration_stats(q: np.ndarray, y: np.ndarray) -> dict:
    """(a) Калибровка y на q: децили по q на val + Brier/skill/slope.

    - децильные корзины: края = np.quantile(q, [0.1..0.9]) на val, корзина =
      np.searchsorted(edges, q) (детерминированно, допускает повторы краёв).
    - Brier = mean((q-y)^2) по всем val-строкам с котируемой q.
    - base = mean(y_val), Brier_base = base(1-base) (Brier константного прогноза).
    - skill = 1 - Brier/Brier_base.
    - slope = OLS-наклон mean_y_decile на mean_q_decile (по непустым корзинам).
    Гейт (a): skill > 0 AND slope > 0 (TRIALS: Brier skill > 0 + decile slope > 0).
    """
    q = np.asarray(q, dtype=float)
    y = np.asarray(y, dtype=float)
    # (a) считается ТОЛЬКО по строкам с котируемой q (docstring: «по всем
    # val-строкам с котируемой q»); NaN покрытия (нет поверхности) не
    # «портят» мере — отбрасываются попарно (q, y).
    finite = np.isfinite(q) & np.isfinite(y)
    q = q[finite]
    y = y[finite]
    n = int(len(q))
    if n == 0:
        return {"n": 0, "base": None, "brier": None, "brier_base": None,
                "skill": None, "slope": None, "gate_a": False, "deciles": [],
                "note": "no finite (q, y) pairs"}
    base = float(y.mean())
    brier = float(np.mean((q - y) ** 2))
    brier_base = base * (1.0 - base)
    skill = (1.0 - brier / brier_base) if brier_base > 0 else float("nan")

    edges = np.quantile(q, np.linspace(0.1, 0.9, 9))  # 9 краёв -> 10 корзин
    bins = np.searchsorted(edges, q)  # 0..9
    deciles: list[dict] = []
    for b in range(10):
        m = bins == b
        nn = int(m.sum())
        deciles.append({
            "bin": b,
            "n": nn,
            "mean_y": float(y[m].mean()) if nn else None,
            "mean_q": float(q[m].mean()) if nn else None,
        })
    ok = [d for d in deciles if d["n"] > 0]
    slope = float("nan")
    if len(ok) >= 2:
        x = np.array([d["mean_q"] for d in ok], dtype=float)
        yy = np.array([d["mean_y"] for d in ok], dtype=float)
        if np.isfinite(x).all() and x.std() > 0:
            slope = float(np.polyfit(x, yy, 1)[0])
    gate = bool(np.isfinite(skill) and skill > 0
                and np.isfinite(slope) and slope > 0)
    return {
        "n": n, "base": base, "brier": brier, "brier_base": brier_base,
        "skill": skill, "slope": slope, "gate_a": gate, "deciles": deciles,
    }


def premium_stats(q: np.ndarray, y: np.ndarray) -> dict:
    """(b) Премия y - q: mean/median по группе (только котируемые q)."""
    qm = np.isfinite(np.asarray(q, dtype=float))
    qv = np.asarray(q, dtype=float)[qm]
    yv = np.asarray(y, dtype=float)[qm]
    prem = yv - qv
    return {
        "n": int(len(prem)),
        "premium_mean": float(prem.mean()) if len(prem) else None,
        "premium_median": float(np.median(prem)) if len(prem) else None,
        "mean_y": float(yv.mean()) if len(yv) else None,
        "mean_q": float(qv.mean()) if len(qv) else None,
    }


def reduced_w2_ratio(
    df: pd.DataFrame, seed: int = SEED_RATIO, n_perm: int = N_PERM_RATIO,
    acc_min: float = ACC_MIN, p_max: float = P_MAX,
) -> dict:
    """(4) Сокращённый W2-гейт ``q_rn_ratio``: side = long if ratio>=1 else short.

    Только val; строки dy (y_long != y_short; both-win=0 структурно) с котируемой
    q_rn_ratio. accuracy = mean(pred == факт-победитель); Wilson 95 % CI. Null:
    внутри-дневная перестановка q_rn_ratio (999, seed 20261206),
    p = P(acc_null >= obs). Гейт: acc >= 0.60 AND p <= 0.05.
    """
    if not {"y_long", "y_short", "q_rn_ratio", "day"}.issubset(df.columns):
        raise ValueError("reduced_w2_ratio: need y_long, y_short, q_rn_ratio, day")
    sub = df.loc[
        (df["y_long"].astype(int) != df["y_short"].astype(int))
        & df["q_rn_ratio"].notna()
    ].copy()
    if not len(sub):
        return {"n": 0, "accuracy": None, "wilson_ci_95": None, "gate_4": False,
                "note": "no dy rows with quoted q_rn_ratio"}
    ratio = sub["q_rn_ratio"].to_numpy(dtype=float)
    pred_long = ratio >= 1.0
    fact_long = sub["y_long"].astype(int).to_numpy() == 1
    correct = (pred_long == fact_long).astype(float)
    acc = float(correct.mean())
    low, high = wilson_ci(int(correct.sum()), int(len(correct)))
    days, inv = np.unique(_dt_ns(sub["day"]), return_inverse=True)
    groups = [np.flatnonzero(inv == i) for i in range(len(days))]

    rng = np.random.default_rng(seed)
    counted = 0
    null_accs: list[float] = []
    for _ in range(n_perm):
        perm = ratio.copy()
        for idx in groups:
            j = rng.permutation(len(idx))
            perm[idx] = ratio[idx[j]]
        null_acc = float(np.mean((perm >= 1.0) == fact_long))
        null_accs.append(null_acc)
        if null_acc >= acc:
            counted += 1
    p = float((counted + 1.0) / (n_perm + 1.0))
    gate = bool(acc >= acc_min and p <= p_max)
    return {
        "n": int(len(sub)),
        "n_days": int(len(days)),
        "accuracy": acc,
        "wilson_ci_95": [round(low, 6), round(high, 6)],
        "n_correct": int(correct.sum()),
        "p_within_day": p,
        "null_mean": float(np.mean(null_accs)),
        "null_std": float(np.std(null_accs)),
        "gate_4": gate,
        "gate_min_acc": acc_min,
        "gate_p_max": p_max,
    }


# ---------------------------------------------------------------------------
# (c) verbatim W1-гейт: построение CLI-форм и парсинг отчёта w1_lift_harness.py
# ---------------------------------------------------------------------------

def build_w1_cli(block: Path, labels_dir: Path, side: str, *, run_id: str | None = None) -> dict:
    """Точная CLI-форма verbatim W1-гейта (аргументы w1_lift_harness.py).

    run_id по умолчанию ``W1-RN-ALL-{side}``; out-prefix ``reports/w1-RN-{side}``.
    Возвращает {side, argv, display}: argv — аргументы ПОСЛЕ имени скрипта.
    """
    rd = run_id or f"W1-RN-ALL-{side}"
    argv = [
        "scripts/w1_lift_harness.py",
        "--block", str(block),
        "--block-name", W1_BLOCK_NAME,
        "--labels-dir", str(labels_dir),
        "--front", str(W1_FRONT),
        "--families-config", str(W1_FAMILIES),
        "--side", side,
        "--run-id", rd,
        "--out-prefix", f"reports/w1-RN-{side}",
    ]
    return {"side": side, "argv": argv, "display": ".\\scripts\\run.ps1 " + " ".join(argv)}


def w1_json_path(out_prefix_dir: Path, prefix_name: str, side: str, run_id: str) -> Path:
    """Путь json, который пишет w1_lift_harness.py (out-prefix-* соглашение).

    Harness writes ``{prefix.name}-{block_name}-{side}-{run_id}.json``, where the
    ``--out-prefix`` passed by :func:`build_w1_cli` is ``reports/w1-RN-<side>``
    (side already inside ``prefix.name``).  So the file is
    ``w1-RN-<side>-RN-<side>-<run_id>.json`` (A2 MATERIAL fix: we used to look
    for ``w1-RN-RN-<side>-...`` which the harness never writes).
    """
    return out_prefix_dir / (
        f"{prefix_name}-{side}-{W1_BLOCK_NAME}-{side}-{run_id}.json")


def parse_w1_report(payload: dict) -> dict:
    """Преобразовать отчёт w1_lift_harness.py в per-feature-вердикт (парсер (c))."""
    meta = payload.get("meta", {})
    cells = payload.get("cells", [])
    by_feature: dict[str, dict] = {}
    for c in cells:
        if c.get("bin") == "_na":
            continue
        f = c["feature"]
        row = {
            "cell": c["id"], "bin": c["bin"], "n": c.get("n"),
            "n_cost_ok": c.get("n_cost_ok"), "lift": c.get("lift"),
            "p_perm": c.get("p_perm"),
            "wfcv_pos": c.get("wfcv", {}).get("n_pos"),
            "wfcv_computable": c.get("wfcv", {}).get("n_computable"),
            "gate": c.get("gate", False),
        }
        bf = by_feature.setdefault(f, {"feature": f, "cells": [], "n_passing": 0,
                                       "max_lift": None, "max_lift_bin": None})
        bf["cells"].append(row)
        if row["lift"] is not None and (
                bf["max_lift"] is None or row["lift"] > bf["max_lift"]):
            bf["max_lift"] = row["lift"]
            bf["max_lift_bin"] = row["bin"]
        if row["gate"]:
            bf["n_passing"] += 1
    return {
        "side": meta.get("side"),
        "block": meta.get("block"),
        "run_id": meta.get("run_id"),
        "confirm_global_base_cost_ok": payload.get("segments", {})
        .get("confirm", {}).get("global_base_cost_ok"),
        "features": sorted(by_feature.values(), key=lambda d: d["feature"]),
        "max_cell_null_confirm": payload.get("max_cell_null_confirm", {}),
        "verdict": payload.get("verdict", {}),
    }


def run_w1_gate(block: Path, *, dry_run: bool, out_dir: Path) -> dict:
    """(c) Явное исполнение verbatim W1-гейта для long+short.

    dry_run=True: ничего не запускает и не читает блок — только строит и печатает
    CLI-формы (проверка без блока). Иначе: subprocess w1_lift_harness.py на обе
    стороны, парсит json-отчёты harness'а. Whitelist harness'а включает RN
    (w1_lift_harness.py, --block-name S|K|B|V|O|Q|M|W|I5|RN), поэтому (c) реально
    исполняется; при сбое subprocess — status="failed" с причиной, без падения.
    """
    forms = [build_w1_cli(block, LABELS_LONG, "long"),
             build_w1_cli(block, LABELS_SHORT, "short")]
    if dry_run:
        return {"dry_run": True, "status": "dry-run",
                "commands": [f["display"] for f in forms],
                "w1_block_name": W1_BLOCK_NAME,
                "w1_allowed_block_names": list(W1_ALLOWED_BLOCK_NAMES),
                "w1_whitelist_note": (
                    f"w1_lift_harness.py принимает --block-name из "
                    f"{list(W1_ALLOWED_BLOCK_NAMES)}; {W1_BLOCK_NAME!r} входит в "
                    f"whitelist — (c) исполняется verbatim как subprocess.")}
    out: dict = {"dry_run": False, "status": "run", "sides": {}}
    for f in forms:
        side = f["side"]
        rd = f"W1-RN-ALL-{side}"
        proc = subprocess.run(
            ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass",
             "-File", str(ROOT / "scripts" / "run.ps1"), *f["argv"]],
            capture_output=True)  # raw bytes; консоль harness'а может быть не UTF-8
        err = (proc.stderr or b"").decode("utf-8", errors="replace")
        jp = w1_json_path(out_dir, "w1-RN", side, rd)
        if proc.returncode == 0 and jp.exists():
            payload = json.loads(jp.read_text(encoding="utf-8"))
            out["sides"][side] = {
                "status": "ok", "report_file": str(jp.relative_to(ROOT)),
                "report_sha256": sha256_file(jp),
                "parse": parse_w1_report(payload),
            }
        else:
            out["sides"][side] = {
                "status": "failed", "returncode": proc.returncode,
                "stderr_tail": err[-1200:],
            }
    return out


# ---------------------------------------------------------------------------
# Загрузка данных (детерминированные конкатенации)
# ---------------------------------------------------------------------------

def load_labels(labels_dir: Path, side: int) -> pd.DataFrame:
    """Все per-contract label parquet, детерминированный sorted glob (как harness).

    Возвращает (contract_id str, day datetime64[ns], y, atr_pct); side подставляется
    аргументом (long=1, short=-1), не зависит от метаданных файла.
    """
    parts = sorted(labels_dir.glob("*.parquet"))
    if not parts:
        raise FileNotFoundError(f"no label parquet under {labels_dir}")
    frames = []
    for p in parts:
        frames.append(pd.read_parquet(p, columns=["contract_id", "day", "y", "atr_pct"]))
    df = pd.concat(frames, ignore_index=True)
    df["contract_id"] = df["contract_id"].astype(str)
    df["day"] = pd.Series(_dt_ns(df["day"]), index=df.index)
    df["side"] = int(side)
    df["y"] = df["y"].astype(int)
    return df


def load_block(path: Path) -> pd.DataFrame:
    df = pd.read_parquet(path)
    missing = [c for c in BLOCK_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"{path}: block is missing required columns {missing}")
    df["contract_id"] = df["contract_id"].astype(str)
    df["day"] = pd.Series(_dt_ns(df["day"]), index=df.index)
    return df


def merge_block(df: pd.DataFrame, block: pd.DataFrame) -> pd.DataFrame:
    """Left-merge блока на лейблы по (contract_id, day); 1:1, отсутствие -> NaN."""
    m = df.merge(
        block.drop_duplicates(subset=["contract_id", "day"]),
        on=["contract_id", "day"], how="left", indicator=True)
    if len(m) != len(df):
        raise ValueError(f"merge multiplied rows: {len(df)} -> {len(m)}")
    return m.drop(columns=["_merge"])


def asset_map(front: pd.DataFrame) -> dict[str, str]:
    """secid -> asset из front-календаря (детерминированно; контракт = 1 asset)."""
    f = front.drop_duplicates(subset=["secid"])[["secid", "asset"]]
    return {str(r.secid): str(r.asset) for r in f.itertuples(index=False)}


def _dir_sha256(directory: Path) -> str:
    """Детерминированный хэш директории: sha256 sorted "filename|sha256" строк."""
    rows = []
    for p in sorted(directory.glob("*.parquet")):
        rows.append(f"{p.name}|{sha256_file(p)}")
    return hashlib.sha256("\n".join(rows).encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# (b) диагностика премии (train+val; test исключён)
# ---------------------------------------------------------------------------

def premium_by_side(
    labels: pd.DataFrame, block: pd.DataFrame, qcol: str,
    non_test_mask: np.ndarray, sec2asset: dict[str, str],
) -> dict:
    """(b) для одной стороны: премия y - q по стороне/семействам/режимам.

    Режим = терциль atr_pct (PIT <= D-1, из лейблов) в пределах календарного года
    («vol/год»; детерминированно). Диагностика, не гейт.
    """
    m = merge_block(labels, block)
    m = m.loc[non_test_mask].copy()
    m["asset"] = m["contract_id"].map(sec2asset)
    q = pd.to_numeric(m[qcol], errors="coerce").to_numpy(dtype=float)
    y = m["y"].astype(int).to_numpy()
    atr = pd.to_numeric(m["atr_pct"], errors="coerce").to_numpy(dtype=float)
    days = _dt_ns(m["day"])
    years = pd.DatetimeIndex(pd.to_datetime(days)).year.to_numpy()

    quoted = np.isfinite(q)
    by_side = premium_stats(q, y)

    fam: list[dict] = []
    for asset in sorted({a for a in m["asset"].dropna().unique()}):
        mm = m["asset"] == asset
        fam.append({"asset": str(asset), **premium_stats(q[mm], y[mm])})

    regimes: list[dict] = []
    yearly_terc = {}
    for yr in sorted(set(int(v) for v in years)):
        av = atr[(years == yr) & np.isfinite(atr)]
        if len(av) < 9:
            continue
        q1, q2 = np.quantile(av, [1 / 3, 2 / 3])
        yearly_terc[int(yr)] = (float(q1), float(q2))
    for yr, (q1, q2) in yearly_terc.items():
        ym = years == yr
        for label, lo, hi in (("lo", -float("inf"), q1),
                              ("mid", q1, q2),
                              ("hi", q2, float("inf"))):
            rm = ym & (atr > lo) & (atr <= hi)
            regimes.append({f"y{yr}_{label}": premium_stats(q[rm], y[rm])})
    return {"by_side": by_side, "quoted_n": int(quoted.sum()),
            "by_family": fam, "by_regime_diagnostic": regimes}


# ---------------------------------------------------------------------------
# Отчёт
# ---------------------------------------------------------------------------

def render_markdown(result: dict, rid: str, report_sha256: str) -> str:
    a = result["a_calibration"]
    r4 = result["r4_reduced_w2"]
    c = result["c_w1_gate"]
    lines = [
        f"# rn_tests — TASK-B · W3 q_rn harness (T-20261206-03, run {rid})",
        "",
        f"git {result['git_sha']} · json sha256 {report_sha256}",
        "",
        "Pre-registration: `docs/experiments/TRIALS.md` T-20261206-03 + "
        "`docs/research/PLAN-20261206-lift-program.md` §3. **test (day > 2025-09-26) "
        "не используется**: только assert + сводка.",
        "",
        "## Сегменты (строки лейблов)",
        f"- long: train {result['segments']['long']['n_train']} / "
        f"val {result['segments']['long']['n_val']} / "
        f"test {result['segments']['long']['n_test']} (не читается)",
        f"- short: train {result['segments']['short']['n_train']} / "
        f"val {result['segments']['short']['n_val']} / "
        f"test {result['segments']['short']['n_test']} (не читается)",
        "",
        "## (a) Калибровка q_rn_long vs y_long на val",
        f"- n {a['n']} · base {a['base']:.4f} · Brier {a['brier']:.4f} · "
        f"Brier_base {a['brier_base']:.4f} · **skill {a['skill']:+.4f}** · "
        f"slope {a['slope']:+.4f} · **gate_a {a['gate_a']}**",
        "",
        "| decile | n | mean_y | mean_q |",
        "|---|---:|---:|---:|",
    ]
    for d in a["deciles"]:
        lines.append(
            f"| {d['bin']} | {d['n']} | {d['mean_y'] if d['mean_y'] is not None else '-'} | "
            f"{d['mean_q'] if d['mean_q'] is not None else '-'} |")
    bp = result["b_premium"]
    lines += [
        "",
        "## (b) Премия y − q_rn (train+val, test исключён)",
        "| сторона | n(quoted) | премия mean | премия median | mean_y | mean_q |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for side, d in bp.items():
        s = d["by_side"]
        lines.append(
            f"| {side} | {d['quoted_n']} | {s['premium_mean']} | {s['premium_median']} | "
            f"{s['mean_y']} | {s['mean_q']} |")
    lines += [
        "",
        "## (c) Verbatim W1-гейт (субпроцесс)",
        f"- status: **{c.get('status')}**",
    ]
    if c.get("dry_run"):
        lines += ["", "CLI-формы (dry-run, без запуска):", ""]
        for cmd in c["commands"]:
            lines += ["```text", cmd, "```"]
        lines += ["", f"- whitelist w1_lift_harness.py: {c['w1_allowed_block_names']}",
                  f"- {c['w1_whitelist_note']}", ""]
    else:
        for side, s in c.get("sides", {}).items():
            lines += [f"- **{side}**: status {s.get('status')}"]
            if s.get("status") == "ok":
                p = s["parse"]
                lines += [
                    f"  - block_accepted: {p['verdict'].get('block_accepted')} · "
                    f"passing cells {p['verdict'].get('n_passing_cells')}",
                    f"  - global_base_cost_ok confirm: "
                    f"{p['confirm_global_base_cost_ok']} · max-cell null emp_p "
                    f"{p['max_cell_null_confirm'].get('emp_p')}",
                ]
                for f_ in p["features"]:
                    lines += [f"  - `{f_['feature']}`: max lift "
                              f"{f_['max_lift']} (bin {f_['max_lift_bin']}), "
                              f"passing {f_['n_passing']}"]
            else:
                lines += [f"  - returncode {s.get('returncode')}: "
                          f"{s.get('stderr_tail', '')[-200:]}"]
    lines += [
        "",
        "## (4) q_rn_ratio — сокращённый W2-гейт (val, dy-строки)",
        f"- n {r4['n']} · accuracy {r4.get('accuracy')} · "
        f"Wilson 95% {r4.get('wilson_ci_95')}",
        f"- within-day null p {r4.get('p_within_day')} "
        f"(null {r4.get('null_mean')}±{r4.get('null_std')}) · **gate_4 {r4.get('gate_4')}**",
        "",
        "## Общий вердикт блока q_rn",
        f"- (a) gate_a: **{a['gate_a']}** · (4) gate_4: **{r4.get('gate_4')}** · "
        f"(c) W1-gate: {c.get('status')}",
        f"- PASS-формула (TRIALS): PASS ⇔ (a) И [(c) ИЛИ ΔL≥+0.10 поверх W2] — "
        f"заполняет оркестратор после наличия реального блока.",
        "",
    ]
    return "\n".join(lines) + "\n"


def assemble_report(
    rid: str, block_path: Path, block: pd.DataFrame, long_df: pd.DataFrame,
    short_df: pd.DataFrame, front: pd.DataFrame, c_w1: dict,
    label_dirs_sha: dict | None = None,
) -> dict:
    long_m = merge_block(long_df, block)
    short_m = merge_block(short_df, block)
    tr_l, va_l, te_l = segment_masks(long_m["day"].to_numpy())
    tr_s, va_s, te_s = segment_masks(short_m["day"].to_numpy())
    assert te_l.sum() == te_s.sum(), "side day axis mismatch"
    # test используется ТОЛЬКО как счёт/assert «не используется»: все гейты ниже
    # работают на val или non-test масках (RULES §3.2 — test не читается).
    assert (va_l & te_l).sum() == 0 and (tr_l & te_l).sum() == 0 \
        and (va_s & te_s).sum() == 0
    n_test_rows = int(te_l.sum()) + int(te_s.sum())

    # (a) q_rn_long vs y_long на val: тест-строки сюда не попадают по построению
    q_l = long_m.loc[va_l, "q_rn_long"].to_numpy(dtype=float)
    y_l = long_m.loc[va_l, "y"].astype(int).to_numpy()
    cal = calibration_stats(q_l, y_l)

    # (4) пары long/short (внутренний merge по (contract_id, day)) + ratio; только val
    pairs = long_m[["contract_id", "day", "y"]].rename(columns={"y": "y_long"}) \
        .merge(short_m[["contract_id", "day", "y"]].rename(columns={"y": "y_short"}),
               on=["contract_id", "day"], how="inner")
    pairs = pairs.merge(
        block.drop_duplicates(subset=["contract_id", "day"])[["contract_id", "day", "q_rn_ratio"]],
        on=["contract_id", "day"], how="left")
    _, va_p, te_p = segment_masks(pairs["day"].to_numpy())
    assert (va_p & te_p).sum() == 0  # (4) только val (RULES)
    r4 = reduced_w2_ratio(pairs.loc[va_p].reset_index(drop=True))

    # (b) диагностика премии на train+val для каждой стороны
    sec2asset = asset_map(front)
    b_long = premium_by_side(long_df, block, "q_rn_long", tr_l | va_l, sec2asset)
    # premium_by_side маскирует по индексам long_df; для short свой фрейм
    b_short = premium_by_side(short_df, block, "q_rn_short", tr_s | va_s, sec2asset)
    b_premium = {"long": b_long, "short": b_short}

    labels_meta = {
        "long_dir": str(LABELS_LONG),
        "short_dir": str(LABELS_SHORT),
    }
    if label_dirs_sha is not None:
        labels_meta["long_sha256"] = label_dirs_sha.get("long")
        labels_meta["short_sha256"] = label_dirs_sha.get("short")

    return {
        "task": "TASK-B (W3 q_rn harness, T-20261206-03)",
        "run_id": rid,
        "git_sha": repo_git_sha(),
        "block": {"path": str(block_path), "sha256": sha256_file(block_path),
                  "n_rows": int(len(block))},
        "labels": labels_meta,
        "segments": {
            "long": {"n_train": int(tr_l.sum()), "n_val": int(va_l.sum()),
                     "n_test": int(te_l.sum())},
            "short": {"n_train": int(tr_s.sum()), "n_val": int(va_s.sum()),
                      "n_test": int(te_s.sum())},
            "test_row_count_note": (
                f"test rows {n_test_rows} are counted for the 'test not used' "
                f"assert only — never fed to (a)/(b)/(4)/(c)"),
        },
        "a_calibration": cal,
        "b_premium": b_premium,
        "c_w1_gate": c_w1,
        "r4_reduced_w2": r4,
        "test_status": "not used",
        "verdict_formula": (
            "PASS ⇔ (a) gate_a=True AND ((c) W1-block-accepted OR ΔL≥+0.10 over W2) "
            "-- filled by orchestrator once the real RN block exists; test not eaten"),
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--block", type=Path, required=True, help="rn.parquet (блок RN)")
    p.add_argument("--run-id", required=True)
    p.add_argument("--dry-run", action="store_true",
                   help="(c): только печать CLI-форм W1 (без блока/запуска)")
    p.add_argument("--labels-dir-long", type=Path, default=LABELS_LONG)
    p.add_argument("--labels-dir-short", type=Path, default=LABELS_SHORT)
    p.add_argument("--front", type=Path, default=W1_FRONT)
    p.add_argument("--out-dir", type=Path, default=OUT_DIR_DEFAULT)
    return p.parse_args(argv)


def _rel_or_abs(path: Path) -> str:
    """Путь относительно ROOT, если внутри; иначе абсолютный (для out-dir вне ROOT)."""
    try:
        return str(path.resolve().relative_to(ROOT.resolve()))
    except ValueError:
        return str(path.resolve())


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    c_w1 = run_w1_gate(args.block, dry_run=args.dry_run, out_dir=args.out_dir)
    if args.dry_run:
        print("== dry-run: verbatim W1 CLI-формы (c), без запуска ==")
        for cmd in c_w1["commands"]:
            print(cmd)
        print(f"-- w1 whitelist: {c_w1['w1_allowed_block_names']}; "
              f"note: {c_w1['w1_whitelist_note']}")
        result = {
            "task": "TASK-B (W3 q_rn harness, T-20261206-03) — dry-run",
            "run_id": args.run_id,
            "git_sha": repo_git_sha(),
            "dry_run": True,
            "c_w1_gate": c_w1,
            "note": "dry-run: блок не читался, (a)/(b)/(4) не считались; "
                    "CLI-формы (c) — в c_w1_gate.commands",
            "test_status": "not used",
        }
        md_body = ("# rn_tests — dry-run\n\n"
                   + json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    else:
        block = load_block(args.block)
        long_df = load_labels(args.labels_dir_long, side=1)
        short_df = load_labels(args.labels_dir_short, side=-1)
        front = pd.read_parquet(args.front)
        # критичный инвариант TASK-B: день обязан быть datetime64[ns]
        for name, d in (("long", long_df), ("short", short_df), ("block", block)):
            assert d["day"].dtype == np.dtype("datetime64[ns]"), \
                f"{name}: day must be datetime64[ns]"
        label_dirs_sha = {
            "long": _dir_sha256(args.labels_dir_long),
            "short": _dir_sha256(args.labels_dir_short),
        }
        result = assemble_report(args.run_id, args.block, block, long_df,
                                 short_df, front, c_w1, label_dirs_sha=label_dirs_sha)
        md_body = None

    args.out_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.out_dir / f"rn-tests-{args.run_id}.json"
    md_path = args.out_dir / f"rn-tests-{args.run_id}.md"
    body = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    report_sha = hashlib.sha256(body.encode("utf-8")).hexdigest()
    json_path.write_text(body, encoding="utf-8")
    md_path.write_text(
        md_body if md_body is not None else render_markdown(result, args.run_id, report_sha),
        encoding="utf-8")
    manifest = {
        "run_id": args.run_id, "task": "TASK-B (W3 q_rn harness)",
        "git_sha": repo_git_sha(),
        "dry_run": bool(args.dry_run),
        "artifacts": {
            json_path.name: {"sha256": report_sha},
            md_path.name: {"sha256": sha256_file(md_path)},
        },
    }
    if not args.dry_run:
        manifest["inputs"] = {
            "block_sha256": result["block"]["sha256"],
            "long_labels_sha256": result["labels"]["long_sha256"],
            "short_labels_sha256": result["labels"]["short_sha256"],
        }
    man_path = args.out_dir / f"rn-tests-{args.run_id}.manifest.json"
    man_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
                        encoding="utf-8")
    print(json.dumps({
        "run_id": args.run_id, "dry_run": bool(args.dry_run),
        "reports": [_rel_or_abs(json_path), _rel_or_abs(md_path),
                    _rel_or_abs(man_path)],
        "gate_a": result.get("a_calibration", {}).get("gate_a"),
        "gate_4": result.get("r4_reduced_w2", {}).get("gate_4"),
        "w1_status": c_w1.get("status", "dry-run"),
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
