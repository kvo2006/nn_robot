"""SURGE P3 — канон-раннер sequence-моделей (xLSTM vs Mamba 120×8 + aggregate-абляция)
на df-c1 (PLAN-20261224v, P3, пре-рег T-20261224-85 + AMEND-5, 2026-12-25).

Протокол (AMEND-5, §0.1c п.3 — метод исполнителя):

1. **df-c1** — immutable артефакт ``data/processed/datasets/df-c1-20261225``
   (features float32 [1 197 785 × 103], group.json — единый источник истины;
   read-only; hard-cut <= VAL_END 2025-04-23; n_test=0).  Рабочего конфига
   колонок НЕТ: sequence-каналы — ровно 8 фиксированных PIT-фич группы base
   (``SEQ_CHANNELS``, порядок важен), значения СЫРЫЕ (до impute).  Колонка
   без группы в ``group.json`` -> raise (D1, не тихий 'other').

2. **Seq** = float32 [N, L=120, C=8] + NaN там, где истории < L / нет бара.
   Построение каузальное per-name: для бара i берутся ДО 120 предыдущих баров
   ТОГО ЖЕ имени по хронологии ``(secid, day, hour)`` строго < текущего бара
   (own-history; НЕ «та же session» — просто строго раньше по (day, hour)).
   Rows df-c1 каноничны: сгруппированы по имени и (day, hour)-отсортированы,
   одна строка на (имя, day, hour) (assert).  Контекст — это в точности
   предыдущие строки блока имени.  Lookahead-страж AMEND-5: в seq-контекст
   никогда не попадает бар >= текущего (по построению); тест-сегмент
   (day > VAL_END) не читается (assert в load + в SequenceBuilder);
   контекст eval-бара фолда может содержать более ранние бары того же фолда —
   это допустимо и каузально (AMEND-5, «строго раньше»).
   Память: построение per-fold подматрицами (rows tr∪ev фолда), внутри —
   сборка чанками; пик <= ~5 ГБ на фолд.  Пилование — только подмножество строк.

3. **CV**: ``cv_folds(n_folds=8, purge_own=8, embargo_own=24)`` (fold 0 warm-up;
   relabel split->train, как P1/H2).  Fold 1 зарезервирован под вложенный отбор
   (ячейки S -> NaN на покрытии < MIN_FOLD=2, как stack70 в P2).

4. **Вложенный отбор hp и ПОБЕДИТЕЛЯ (xLSTM vs Mamba) — ОДИН раз на train-части
   внешнего fold 1** (``folds[1].train_mask``): внутренние purged-срезы 80/20 по
   T (``nested_inner_split`` P2, purge/embargo 8/24 own-bar);
   ``select_xlstm_hyperparams`` / ``select_mamba_hyperparams`` вызываются на
   одном вложенном срезе; победитель — по ``rep.best_ic`` внутреннего
   перслот-рангового IC (primary = pre-реговый кандидат; post-hoc выбор после
   чисел ЗАПРЕЩЁН — урок P2).  HP/победитель замораживаются на внешние фолды 2..7.

5. **Внешние фолды 2..7** -> OOF: ``S_seq`` (победитель), ``S_xlstm``,
   ``S_mamba`` (обе компоненты, отчётно), ``S_agg`` (абляция «120→агрегаты»:
   mean/std/skew по каналам, MLP-rank, фикс. AGG_HP), ``S_n1`` = frozen
   ``.tmp/hh_h2_n1_S_oof.npy`` (reference).  M0b НЕ обязателен (AMEND-5: снят
   как не-гейт) — by default skipped, отчётно.

6. **IC**: ``rank_ic(z(S) + λ·z(orc), ret24)`` (λ=0.10, orc=rank_pct_h8,
   ret24=ret_net_h24, min_names=20; метод канона P0/P1).  **Первичная таблица —
   на покрытии фолдов 2..7** (согласовано с S_seq); ``ic_full`` (1..7) —
   диагностика.  fold_ics — для парного bootstrap (B=1000, seed=20261225).

7. **Ворота** (primary = ``S_seq``):
   - **G1** = IC(S_seq) >= 0.117;
   - **G2** = IC(S_seq) >= 0.135 **И** парный bootstrap S_seq vs n1
     (фолды 2..7): ΔIC > 0 и CI ∌ 0.
   - **Устойчивость G2** (доп., зафиксировать в отчёте): (а) ``robustness_grid``
     — сетка из 6 детерминированных конфигов вокруг hp победителя (сид- и
     hp-вариации): IC >= 0.135 в >= 5/6; (б) ``by_year_ic`` — по 7 календарным
     год-блокам 2019–2025 годовой raw IC > 0 (без blend).  ОГРАНИЧЕНИЕ:
     покрытие S_seq = фолды 2..7, год 2019 лежит ЦЕЛИКОМ в фолдах 0–1 =>
     для primary год-2019 структурно вне покрытия (n_slots=0, флаг
     ``not_covered``); критерий оценивается на присутствующих годах.
   - Отчётные ΔIC (не ворота): seq − agg, xlstm − mamba (парный bootstrap,
     фолды 2..7).

8. **--verify-canon-table**: λ→IC таблица канона P0 на реальных входных
   (df-h1 + frozen n1 S) — метод-эталон (import из P1/P2).

9. **--compare**: RERUN — байтовое равенство payload + S до tolerance
   (1e-3); при расхождении exit != 0 (D2 fail-fast, ADR-0053 п.5).

Если df-c1 отсутствует — синтетический smoke (ready=false) на клоне
``.tmp/df-c1-synth-p3`` (генератор P1 ``make_synthetic_clone``, n_days=384 чтобы
вложенный inner-val имел > embargo_own=24 own-баров на имя); полный протокол;
отчёт ``reports/surge-p3-20261225-smoke-*``.  Модельный модуль
``src/nn_robot/models/surge_seq.py`` пишет параллельный агент — пока его нет,
смoke/тесты идут c ``--stub-models`` (детерминированные локальные test-doubles
контракта AMEND-5: ridge-rank на последних барах Seq / on Agg; в отчёте
``models_api: "stub"``; РЕАЛЬНЫЙ результат даёт только surge_seq).

**Calling convention (харнесс -> surge_seq, фиксирована):**
- ``Seq`` приходит как [n, L, C] f32 c NaN; ``y_rank``/``slot_of`` — array длины
  n, ВЫРОВНЕННЫЕ по строкам ``Seq``.
- ``select_*(Seq_tr, y_rank, slot_of, tr, val, ...)``: ``tr``/``val`` — ПОЗИЦИИ
  в ``Seq_tr`` (локальные индексы), НЕ глобальные row-id (в отличие от P2, где
  X был full-N; здесь память ограничена per-foot подматрицей).
- ``fit_predict_*(Seq_tr, y_rank_tr, slot_of_tr, Seq_pr, hp, *, seeds, device)``:
  train-блок = первые n_tr строк ``Seq_tr``, predict-блок = ``Seq_pr`` (весь).

Запуск (smoke, синтетика, CPU):
  $env:PYTHONPATH="src;scripts"
  .\\scripts\\run.ps1 scripts/diag/surge_p3_20261225.py --out reports/surge-p3-20261225-smoke-a --stub-models
Полный (df-c1, GPU, после появления surge_seq):
  .\\scripts\\run.ps1 scripts/diag/surge_p3_20261225.py --out reports/surge-p3-20261225-real-a
  .\\scripts\\run.ps1 scripts/diag/surge_p3_20261225.py --out reports/surge-p3-20261225-real-b \\
      --compare reports/surge-p3-20261225-real-a
(СИММЕТРИЧНЫЕ флаги на A/B обязательны — урок P2 EXP-20261225-002 п.6.7.)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "scripts" / "diag"))

import numpy as np
import pandas as pd

from nn_robot.models import hh_b1_gbdr_rank as b1m              # noqa: E402
from nn_robot.signal.hg_portfolio_metrics import VAL_END        # noqa: E402
from surge_p1_20261225 import (                                 # noqa: F401,E402
    load_dataset, make_folds, slot_fold_map,
    rank_ic, _rank_ic_raw, blend_score, fold_ics, paired_bootstrap,
    verify_canon_ic_table, make_synthetic_clone,
    DS_REAL, S_H2_N1,
    LAMBDA, MIN_NAMES, ORC_TARGET, RET24_TARGET,
    N_FOLDS, PURGE_OWN, EMBARGO_OWN, BOOT_B, BOOT_SEED,
)
from surge_p2_20261225 import (                                 # noqa: F401,E402
    assert_all_columns_grouped, nested_inner_split, gate_verdict,
    compare_runs_ok, _payload_p2, _git_sha, _gpu_info, _stable,
    _synthetic_n1,
)

# ---------------------------------------------------------------------------
# канонические константы (фиксация до вычислений; пре-рег T-20261224-85 + AMEND-5)
# ---------------------------------------------------------------------------
WAVE, TRIAL, AMEND = "P3", "T-20261224-85", "AMEND-5"
PLAN = "PLAN-20261224v"
SYNTH_DIR_P3 = ROOT / ".tmp/df-c1-synth-p3"
SEQ_CACHE_DIR = ROOT / ".tmp/df-c1-seq-20261225"

L_SEQ = 120                          # длина own-истории (AMEND-5: L=120)
C_SEQ = 8                            # число каналов
# Порядок каналов ФИКСИРОВАН (AMEND-5; все group=base; индексы из feature_names).
SEQ_CHANNELS = ("ret_1h", "rv_1m", "vol_z", "vwap_dev", "range_pos",
                "ret_overnight", "amihud", "ew_mkt_ret_1h")
SEQ_CACHE_CHUNK = 200_000            # строк на чанк сборки Seq (пик памяти)

MIN_FOLD = 2                         # первичное покрытие = внешние фолды 2..7
G1_GATE = 0.117                      # AMEND-5: контроль волны
G2_GATE = 0.135                      # AMEND-5: цель candidate
S_TOL = 1e-3                         # max|ΔS| допуск RERUN (GPU-движок)
IC_TOL = 1e-3                        # |ΔIC| допуск RERUN / canon-table

NESTED_SEED = 20261225
NESTED_TR_FRAC = 0.80                # внутренний срез: 80 % train / 20 % val по T
NESTED_PURGE = PURGE_OWN
NESTED_EMBARGO = EMBARGO_OWN

# Aggregate-абляция «120 -> агрегаты»: mean/std/skew по каналам -> [N, C*3];
# MLP-rank со ЗАФИКСИРОВАННЫМ hp (паттерн MLP P2; не гейт, только ΔIC-отчёт).
AGG_HP = {"lr": 3e-4, "n_epochs": 4, "dropout": 0.0}

# Устойчивость G2 (AMEND-5): сетка 6 конфигов вокруг победителя (вкл. сид-вариации),
# IC >= 0.135 в >= 5/6; и 7 календарных год-блоков 2019-2025 raw IC > 0.
ROBUST_N_CONFIGS = 6
ROBUST_PASS_N = 5
YEARS = (2019, 2020, 2021, 2022, 2023, 2024, 2025)
MIN_YEAR_SLOTS = 20                  # мин. слотов года для измеримой годовой IC

VAL_END_DATE = pd.Timestamp(VAL_END).normalize().date()


# ---------------------------------------------------------------------------
# D1 (ADR-0053 п.5): колонка без группы -> raise; проверка каналов
# ---------------------------------------------------------------------------

def p3_channel_columns(feature_names: list, group: dict) -> list:
    """Индексы каналов ``SEQ_CHANNELS`` в ``feature_names`` (+D1-guard).

    Каждый канал обязан существовать и быть из группы ``base`` (AMEND-5:
    каналы — PIT-фичи группы base).  Порядок = ``SEQ_CHANNELS`` (важен!).
    """
    assert_all_columns_grouped(feature_names, group)          # D1
    fi = {c: i for i, c in enumerate(feature_names)}
    idx = []
    for c in SEQ_CHANNELS:
        if c not in fi:
            raise AssertionError(f"P3: канал {c!r} отсутствует в feature_names")
        if group.get(c) != "base":
            raise AssertionError(f"P3: канал {c!r} не из группы 'base' "
                                 f"(group={group.get(c)!r})")
        idx.append(fi[c])
    if len(idx) != C_SEQ or len(set(idx)) != C_SEQ:
        raise AssertionError("P3: каналы пересекаются по индексам")
    return idx


# ---------------------------------------------------------------------------
# SequenceBuilder — каузальный per-name seq-контекст (главная инж. часть P3)
# ---------------------------------------------------------------------------

class SequenceBuilder:
    """Строит каузальные own-history окна [N, L, C] f32 c NaN.

    Дизайн (AMEND-5):
    * Строки индекса каноничны: сгруппированы по ``name_col`` и (day, hour)-
      отсортированы, одна строка на (имя, day, hour) — assert в ``__init__``.
    * Для бара r контекст = предыдущие <= L строк ТОГО ЖЕ имени (соседние
      строки блока, строго раньше по (day, hour)): глобальные row-id
      ``r-1-t`` для t=0..L-1, ограниченные началом блока имени (NaN при
      нехватке истории).
    * ОСУЩЕСТВЛЯЕМО memory-friendly: ``build(rows)`` собирает подматрицу для
      произвольного подмножества строк чанками ``SEQ_CACHE_CHUNK``; контекст
      тянется из полного ``Xc`` (N×C f32, ~38 МБ на df-c1), не из подмножества.
    * no-test-read: ``__init__`` assert day_max <= VAL_END.
    """

    def __init__(self, index: pd.DataFrame, Xch: np.ndarray, *,
                 L: int = L_SEQ, chunk: int = SEQ_CACHE_CHUNK,
                 prebuilt: np.ndarray | None = None):
        day_max = pd.Timestamp(index["day"].max()).date()
        if day_max > VAL_END_DATE:
            raise AssertionError(
                f"SequenceBuilder: index содержит день {day_max} > VAL_END "
                f"{VAL_END_DATE} — test читать запрещено")
        n = len(index)
        if Xch.ndim != 2 or Xch.shape[0] != n:
            raise AssertionError(
                f"SequenceBuilder: Xch {Xch.shape} != index rows {n}")
        X = np.asarray(Xch, dtype=np.float32)
        if prebuilt is not None:
            pb = np.asarray(prebuilt, dtype=np.float32)
            if pb.ndim != 3 or pb.shape[0] != n or pb.shape[1] != int(L) \
                    or pb.shape[2] != X.shape[1]:
                raise AssertionError(
                    f"SequenceBuilder: prebuilt {pb.shape} != (n={n}, L={L}, "
                    f"C={X.shape[1]})")
        nm = index["name_col"].to_numpy(dtype=np.int64)
        day64 = pd.to_datetime(index["day"]).to_numpy(dtype="datetime64[us]")
        hour = index["hour"].to_numpy()
        # каноническая (day, hour)-сортировка внутри имени == идентичность
        chk = np.lexsort((hour, day64, nm))
        if not np.array_equal(chk, np.arange(n)):
            raise AssertionError("index не каноничен: не (name, day, hour)-порядок")
        # уникальность (имя, day, hour)
        uniq = np.empty(n, dtype=bool)
        uniq[0] = True
        uniq[1:] = ~((nm[1:] == nm[:-1]) & (day64[1:] == day64[:-1])
                     & (hour[1:] == hour[:-1]))
        if not uniq.all():
            raise AssertionError("index: есть дубли (имя, day, hour)")
        # начало блоков имён (глобальные row-id)
        starts = np.flatnonzero(np.r_[True, nm[1:] != nm[:-1]])
        block_start = np.full(n, -1, dtype=np.int64)
        block_start[starts] = starts
        np.maximum.accumulate(block_start, out=block_start)
        self.index = index
        self.X = X
        self.name = nm
        self.block_start = block_start
        self.L = int(L)
        self.chunk = max(1, int(chunk))
        self.n = n
        self.prebuilt = pb if prebuilt is not None else None

    # ---- контекст (для тестов и аудита) -----------------------------------
    def context(self, rows: np.ndarray) -> tuple:
        """(WI int32 [n,L], valid bool [n,L]) — глобальные row-id контекста.

        ``WI[k, t]`` — глобальный row-id t-го предыдущего бара (t=0 — самый
        свежий); ``valid[k, t]`` — истина только когда этот бар существует
        (тот же блок имени, строго раньше).  Детерминированно.
        """
        rows = np.asarray(rows, dtype=np.int64)
        n = len(rows)
        kk = np.arange(self.L, dtype=np.int64)
        offs = rows[:, None] - 1 - kk[None, :]              # (n, L)
        valid = (offs >= self.block_start[rows][:, None]) \
            & (offs >= 0)                                   # тот же блок имени
        wi = np.where(valid, offs, 0).astype(np.int32)
        return wi, valid

    def build(self, rows: np.ndarray) -> np.ndarray:
        """Seq [n, L, C] f32 для подмножества строк (NaN = нет истории).

        Если построен prebuilt-полный тензор (кэш), это просто выборка строк
        (fancy-index копией) — тот же результат, что окна per-fold.
        """
        rows = np.asarray(rows, dtype=np.int64)
        if rows.ndim != 1:
            raise AssertionError("SequenceBuilder.build: rows должен быть 1-D")
        n = len(rows)
        if n == 0:
            return np.empty((0, self.L, self.X.shape[1]), dtype=np.float32)
        if self.prebuilt is not None:
            return np.asarray(self.prebuilt[rows], dtype=np.float32, copy=True)
        wi, valid = self.context(rows)
        Seq = np.empty((n, self.L, self.X.shape[1]), dtype=np.float32)
        for c0 in range(0, n, self.chunk):
            c1 = min(c0 + self.chunk, n)
            seg = np.array(self.X[wi[c0:c1]], dtype=np.float32, copy=True)
            seg[~valid[c0:c1]] = np.nan
            Seq[c0:c1] = seg
        return Seq

    def build_full(self) -> np.ndarray:
        """Полный Seq [N, L, C] (для кэша; ~4.6 ГБ на df-c1)."""
        if self.prebuilt is not None:
            raise AssertionError("build_full вызван на prebuilt-builder")
        return self.build(np.arange(self.n))

    def build_masked(self, mask: np.ndarray) -> np.ndarray:
        """Seq для строк с ``mask`` True (boolean-удобство для фолдов)."""
        return self.build(np.flatnonzero(np.asarray(mask, dtype=bool)))

    def memory_info(self, rows_count: int) -> dict:
        n = int(rows_count)
        return {
            "n_rows": n,
            "bytes_per_row": int(self.L * self.X.shape[1] * 4),
            "total_gb": round(n * self.L * self.X.shape[1] * 4 / 2 ** 30, 2),
        }


# ---------------------------------------------------------------------------
# опциональный кэш полного Seq [N, L, C] (только реальный df-c1; smoke — off)
# ---------------------------------------------------------------------------

def SEQ_CACHE_KEY(data: dict) -> str:
    """Стабильный ключ кэша: payload датасета + геометрия окна.

    payload (``c9d657d1…`` для df-c1) инвариантен immutable-артефакту; L/C —
    геометрия канона.  Смена каналов/L ломает ключ (новый файл, не перезапись).
    """
    mp = data.get("manifest") or {}
    sha = str(mp.get("payload_sha256") or "nosha")
    return f"{sha[:7]}_L{int(L_SEQ)}_C{int(C_SEQ)}"


def _maybe_seq_cache(seqbuilder: SequenceBuilder, index: pd.DataFrame,
                     Xch: np.ndarray, cache_dir: Path, *, key: str
                     ) -> SequenceBuilder:
    """Загрузить/построить полный Seq и вернуть builder с ``prebuilt``.

    ``build(prebuilt[rows])`` — fancy-index выборка: тот же результат, что окна
    per-fold, но без повторного gather'а (быстрее на повторных прогонах).  Кэш
    пишется ТОЛЬКО этим харнессом (single-writer); инвалидация — по ``key``.
    """
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    npy = cache_dir / f"seq-{key}.npy"
    if npy.exists():
        pb = np.load(npy, mmap_mode=None)
        print(f"[seq-cache] кэш: {npy.name} {pb.shape}")
        return SequenceBuilder(index, Xch, prebuilt=pb)
    mi = seqbuilder.memory_info(seqbuilder.n)
    print(f"[seq-cache] построение полного Seq {mi['total_gb']} ГБ (одноразово; "
          f"чанки {seqbuilder.chunk})...")
    pb = seqbuilder.build_full()
    np.save(npy, pb)
    print(f"[seq-cache] сохранено: {npy.name} {pb.shape}")
    return SequenceBuilder(index, Xch, prebuilt=pb)


# ---------------------------------------------------------------------------
# детерминированные test-doubles контракта surge_seq (ТОЛЬКО smoke/тесты)
# ---------------------------------------------------------------------------

def _stub_ridge_beta(X, y, reg: float = 1.0) -> np.ndarray:
    X = np.where(np.isfinite(np.asarray(X, dtype=np.float64)),
                 np.asarray(X, dtype=np.float64), 0.0)
    y = np.nan_to_num(np.asarray(y, dtype=np.float64))
    G = X.T @ X + float(reg) * np.eye(X.shape[1])
    return np.linalg.solve(G, X.T @ y)


def _stub_seq_last(Seq: np.ndarray) -> np.ndarray:
    """Сжатие Seq к последним барам (t=-1): [n, L, C] -> [n, C] (с NaN->0).

    Это детерминированный сигнал stub-моделей («Seq-последние бары», как
    заказано).  NaN (нет истории) -> 0.0.
    """
    S = np.asarray(Seq, dtype=np.float64)
    last = S[:, -1, :]
    return np.where(np.isfinite(last), last, 0.0)


def _stub_inner_ic(pred, y_rank_val, slot_of_val, min_names: int = 2) -> float:
    """Перслот-ранговый IC прогноза vs y_rank (stub; как P2)."""
    so = np.asarray(slot_of_val, dtype=np.int64)
    p = np.nan_to_num(np.asarray(pred, dtype=np.float64))
    y = np.nan_to_num(np.asarray(y_rank_val, dtype=np.float64))
    slots = np.unique(so)
    if len(slots) < 2:
        return 0.0
    width = int(np.bincount(so - so.min()).max())
    P = np.full((len(slots), width), np.nan)
    T = np.full((len(slots), width), np.nan)
    for k, s in enumerate(slots):
        sel = np.flatnonzero(so == s)
        P[k, :len(sel)] = p[sel]
        T[k, :len(sel)] = y[sel]
    return float(_rank_ic_raw(P, T, min_names=min_names))


def _stub_ridge_fit(Xa_tr, y_tr, Xa_pr, *, base_seed: int,
                    n_seeds: int) -> np.ndarray:
    Xa = np.where(np.isfinite(np.asarray(Xa_tr, dtype=np.float64)),
                  np.asarray(Xa_tr, dtype=np.float64), 0.0)
    y = np.nan_to_num(np.asarray(y_tr, dtype=np.float64))
    Xp = np.where(np.isfinite(np.asarray(Xa_pr, dtype=np.float64)),
                  np.asarray(Xa_pr, dtype=np.float64), 0.0)
    pred = np.zeros(Xp.shape[0], dtype=np.float64)
    for sd in range(int(n_seeds)):
        rng = np.random.default_rng(int(base_seed) + int(sd))
        pert = rng.normal(size=Xa.shape[1]) * 0.01
        pred = pred + Xp @ _stub_ridge_beta(Xa + pert, y)
    return np.asarray(pred / max(1, int(n_seeds)), dtype=np.float32)


def _stub_select_seq(Seq_tr, y_rank, slot_of, tr, val, *, name: str,
                     device="gpu", grid=None, seed=20261225):
    """select_*-общий stub: ridge по последним барам Seq, перслот inner-IC.

    ``tr``/``val`` — ПОЗИЦИИ в ``Seq_tr`` (calling convention P3).
    """
    tr = np.asarray(tr, dtype=np.int64)
    val = np.asarray(val, dtype=np.int64)
    Xa = _stub_seq_last(Seq_tr)
    y = np.nan_to_num(np.asarray(y_rank, dtype=np.float64))
    slots = np.asarray(slot_of, dtype=np.int64)
    grid = list(grid) if grid is not None else [
        {"reg": 1.0}, {"reg": 10.0}, {"reg": 0.1}]    # плоские hp (как surge_seq)
    best, best_ic, scores = None, -np.inf, []
    for g in grid:
        beta = _stub_ridge_beta(Xa[tr], y[tr], reg=float(g.get("reg", 1.0)))
        icv = _stub_inner_ic(Xa[val] @ beta, y[val], slots[val])
        scores.append({"hp": g, "ic": round(float(icv), 6)})
        if float(icv) > best_ic:
            best_ic, best = float(icv), g
    best = best or grid[0]
    rep = {"method": "stub-ridge-last-ic", "engine": "stub", "name": name,
           "device": device, "n_candidates": int(len(grid)),
           "best_ic": round(float(best_ic), 6), "scores": scores,
           "seed": int(seed), "stub": True}
    return best, rep


def _stub_select_xlstm(Seq_tr, y_rank, slot_of, tr, val, *, device="gpu",
                       grid=None, seed=20261225):
    return _stub_select_seq(Seq_tr, y_rank, slot_of, tr, val, name="xlstm",
                            device=device, grid=grid, seed=seed)


def _stub_select_mamba(Seq_tr, y_rank, slot_of, tr, val, *, device="gpu",
                       grid=None, seed=20261225):
    # тот же stub-механизм, но со сдвинутым seed, чтобы xLSTM/Mamba давали
    # РАЗНЫЕ stub-кандидатов (иначе победитель тривиален и не тестируется).
    return _stub_select_seq(Seq_tr, y_rank, slot_of, tr, val, name="mamba",
                            device=device, grid=grid, seed=seed + 1000)


def _stub_fit_seq(Seq_tr, y_rank_tr, slot_of_tr, Seq_pr, hp, *, base_seed,
                  seeds, device="gpu"):
    Xa_tr = _stub_seq_last(Seq_tr)
    Xa_pr = _stub_seq_last(Seq_pr)
    y = np.nan_to_num(np.asarray(y_rank_tr, dtype=np.float64))
    pred = _stub_ridge_fit(Xa_tr, y, Xa_pr, base_seed=base_seed,
                           n_seeds=len(seeds))
    return pred, {"engine": "stub-seq", "device": device,
                  "seeds": list(seeds), "hp": hp, "stub": True}


def _stub_fit_xlstm(Seq_tr, y_rank_tr, slot_of_tr, Seq_pr, hp, *, seeds,
                    device="gpu", slot_of_pr=None):
    return _stub_fit_seq(Seq_tr, y_rank_tr, slot_of_tr, Seq_pr, hp,
                         base_seed=1000, seeds=seeds, device=device)


def _stub_fit_mamba(Seq_tr, y_rank_tr, slot_of_tr, Seq_pr, hp, *, seeds,
                    device="gpu", slot_of_pr=None):
    return _stub_fit_seq(Seq_tr, y_rank_tr, slot_of_tr, Seq_pr, hp,
                         base_seed=2000, seeds=seeds, device=device)


def _stub_aggregate_sequence(Seq: np.ndarray) -> np.ndarray:
    """Agg2D [N, C*3] = mean/std/skew по каналам последних L баров (NaN-safe).

    Устойчивость: параметр на строку-канал считается по 3-ему моменту
    стандартизованных значений; при < 2 финитных точек канала ->
    mean=nan->0, std->0, skew->0 (NaN в Agg там, где у канала ВООБЩЕ нет
    финитных точек в окне).
    """
    S = np.asarray(Seq, dtype=np.float64)
    n, L, C = S.shape
    out = np.empty((n, C * 3), dtype=np.float32)
    for c in range(C):
        x = S[:, :, c]
        fin = np.isfinite(x)
        any_fin = fin.sum(1) >= 1
        mu = np.where(any_fin, np.nanmean(np.where(fin, x, 0.0), axis=1), np.nan)
        sd = np.nanstd(np.where(fin, x, 0.0), axis=1)
        sd[~any_fin] = np.nan
        # skew (третий момент стандартиз.): требуется >= 2 финитных точек
        cnt = fin.sum(1).astype(np.float64)                 # число финитных на строку
        mu2 = np.where(any_fin, mu, 0.0)
        xc = np.where(fin, x - mu2[:, None], 0.0)           # NaN-безопасная центровка
        skew = np.where(cnt >= 2, np.einsum("ij,ij->i", xc, xc * xc) / np.maximum(cnt, 1.0), np.nan)
        sd2 = np.where(any_fin, sd, np.nan)
        skew = skew / np.where(sd2 > 0, sd2 ** 3, np.nan)
        out[:, c * 3 + 0] = np.where(any_fin, mu, 0.0)
        out[:, c * 3 + 1] = np.where(any_fin, sd, 0.0)
        out[:, c * 3 + 2] = np.where(np.isfinite(skew), skew, 0.0)
    return out


def _stub_fit_agg(Agg_tr, y_rank_tr, slot_of_tr, Agg_pr, hp, *, seeds,
                  device="gpu"):
    y = np.nan_to_num(np.asarray(y_rank_tr, dtype=np.float64))
    pred = _stub_ridge_fit(np.asarray(Agg_tr, dtype=np.float64), y,
                           np.asarray(Agg_pr, dtype=np.float64),
                           base_seed=3000, n_seeds=len(seeds))
    return pred, {"engine": "stub-agg", "device": device,
                  "seeds": list(seeds), "hp": hp, "stub": True}


def _make_stub_api() -> dict:
    return {
        "SEEDS_MLP": (7, 11, 15, 19, 23),
        "aggregate_sequence": _stub_aggregate_sequence,
        "select_xlstm_hyperparams": _stub_select_xlstm,
        "fit_predict_xlstm_rank": _stub_fit_xlstm,
        "select_mamba_hyperparams": _stub_select_mamba,
        "fit_predict_mamba_rank": _stub_fit_mamba,
        "fit_predict_aggregate_rank": _stub_fit_agg,
    }


_MODEL_API_NAMES = ("SEEDS_MLP", "aggregate_sequence",
                    "select_xlstm_hyperparams", "fit_predict_xlstm_rank",
                    "select_mamba_hyperparams", "fit_predict_mamba_rank",
                    "fit_predict_aggregate_rank")


def _resolve_model_api(use_stub: bool) -> dict:
    """Реальный ``surge_seq`` (семь контрактных имён) ИЛИ stub-набор."""
    if use_stub:
        return _make_stub_api()
    try:
        from nn_robot.models import surge_seq as ss
    except Exception as exc:            # модуль пишет параллельный агент
        raise RuntimeError(
            "surge_seq недоступен (src/nn_robot/models/surge_seq.py): "
            f"{exc}. РЕАЛЬНЫЙ прогон — после появления модуля; механизм-смoke — "
            "флагом --stub-models.") from exc
    missing = [n for n in _MODEL_API_NAMES if not hasattr(ss, n)]
    if missing:
        raise RuntimeError(f"surge_seq: нет контрактных имён: {missing}")
    return {n: getattr(ss, n) for n in _MODEL_API_NAMES}


# ---------------------------------------------------------------------------
# устойчивость G2: сетка конфигов + годовые raw IC
# ---------------------------------------------------------------------------

_NUMERIC_HP_KEYS = ("n_epochs", "epochs", "lr", "learning_rate", "dropout",
                    "dim", "hidden", "reg")


def _hp_bump(hp: dict, key: str, delta) -> dict:
    if key not in hp and key in ("epochs",):
        # allow "epochs" alias for "n_epochs"
        key = "n_epochs"
    if key not in hp:
        return None
    v = hp[key]
    if not isinstance(v, (int, float)):
        return None
    return {**dict(hp), key: float(v) + delta}


def _hp_mult(hp: dict, key: str, factor) -> dict:
    if key not in hp and key in ("learning_rate", "lr"):
        key = "lr"
    if key not in hp:
        return None
    v = hp[key]
    if not isinstance(v, (int, float)):
        return None
    return {**dict(hp), key: float(v) * factor}


def robustness_grid_configs(hp: dict) -> list:
    """6 детерминированных конфигов вокруг hp победителя (AMEND-5, устойчивость).

    Все детерминированы (без RNG на этапе конфигурации): сид-вариации через
    сдвиг ``SEEDS_MLP``; hp-вариации через известные числовые ключи
    (``n_epochs``/``epochs``, ``lr``/``learning_rate``) с фолбэком в сиды.
    Возвращает список dict'ов ``{"name", "hp", "seeds"}`` (ровно 6).
    """
    seeds0 = (7, 11, 15, 19, 23)
    ep_up = _hp_bump(dict(hp), "epochs", +1) or _hp_bump(dict(hp), "n_epochs", +1)
    lr_mult = _hp_mult(dict(hp), "lr", 1.5) or _hp_mult(dict(hp), "learning_rate", 1.5)
    d = [
        {"name": "base",      "hp": dict(hp),          "seeds": seeds0},
        {"name": "seed_1",    "hp": dict(hp),          "seeds": tuple(s + 1000 for s in seeds0)},
        {"name": "seed_2",    "hp": dict(hp),          "seeds": tuple(s + 2000 for s in seeds0)},
        {"name": "seed_3",    "hp": dict(hp),          "seeds": tuple(s + 3000 for s in seeds0)},
        {"name": "epochs_up", "hp": ep_up or dict(hp), "seeds": tuple(s + 4000 for s in seeds0)},
        {"name": "lr_mult",   "hp": lr_mult or dict(hp), "seeds": tuple(s + 5000 for s in seeds0)},
    ]
    assert len(d) == ROBUST_N_CONFIGS
    return d


def robustness_verdict(ic_by_config: dict, *, threshold: float = G2_GATE,
                       pass_n: int = ROBUST_PASS_N) -> dict:
    """Чистая логика устойчивости G2: IC >= threshold в >= pass_n из N конфигов."""
    rows = []
    for name, ic in ic_by_config.items():
        rows.append({"config": name, "ic": round(float(ic), 4),
                     "pass": bool(float(ic) >= threshold)})
    n_pass = int(sum(r["pass"] for r in rows))
    return {"rows": rows, "n_pass": n_pass, "total": int(len(rows)),
            "threshold": float(threshold), "pass_n": int(pass_n),
            "rob_g2_pass": bool(n_pass >= pass_n)}


def by_year_ic(S, ret24, slot_year, slot_fold, *, min_fold: int = MIN_FOLD,
               years=YEARS, min_year_slots: int = MIN_YEAR_SLOTS) -> dict:
    """Годовая raw перслот-ранговая IC (без blend; AMEND-5 «raw, без blend»).

    Покрытие = слоты фолдов >= ``min_fold`` (S P3-config НЕ имеет ячеек фолдов
    < 2).  Год с n_slots == 0 (2019 — вне покрытия primary) -> ``not_covered``.
    """
    out: dict = {}
    for y in years:
        m = (slot_year == y) & (np.asarray(slot_fold, dtype=np.int64) >= min_fold)
        ns = int(np.count_nonzero(m))
        if ns == 0:
            out[y] = {"ic": None, "n_slots": 0}
            continue
        Bf = np.where(m[:, None], S, np.nan)
        out[y] = {"ic": round(float(_rank_ic_raw(Bf, ret24)), 4), "n_slots": ns}
    return out


def by_year_verdict(bymap: dict, *, years=YEARS,
                    min_year_slots: int = MIN_YEAR_SLOTS) -> dict:
    """Вердикт по годовым блокам: все присутствующие (>= мин. слотов) IC > 0."""
    present = [y for y in years
               if int(bymap[y]["n_slots"]) >= min_year_slots]
    not_covered = [y for y in years
                   if int(bymap[y]["n_slots"]) == 0]
    sparse = [y for y in years
              if 0 < int(bymap[y]["n_slots"]) < min_year_slots]
    all_pos = bool(present) and all(
        float(bymap[y]["ic"]) > 0.0 for y in present)
    return {"per_year": bymap,
            "present_years": present, "not_covered": not_covered,
            "sparse_years": sparse, "all_present_positive": bool(all_pos),
            "pass": bool(all_pos)}


# ---------------------------------------------------------------------------
# OOF-фолды sequence-моделей
# ---------------------------------------------------------------------------

def build_S(oof, slot_row, name_col, n_slots, m_names) -> np.ndarray:
    return b1m.build_oof_score_matrix(oof, slot_row, name_col, n_slots, m_names)


def _fold_rows(f: dict, y_rank: np.ndarray) -> dict:
    """rows (tr-first + eval) для фолда + aligned индексы.

    ``rows`` — глобальные row-id, ``tr`` — позиции train-строк ПЕРВЫМИ,
    ``ev`` — позиции eval-строк после них (calling convention P3: модель
    получает Seq = rows и разделяет по позициям ``n_tr``).
    """
    trm = np.asarray(f["train_mask"], dtype=bool) & np.isfinite(y_rank)
    evm = np.asarray(f["eval_mask"], dtype=bool)
    tr = np.flatnonzero(trm)
    ev = np.flatnonzero(evm)
    rows = np.concatenate([tr, ev])
    return {
        "rows": rows, "tr": tr, "ev": ev, "n_tr": int(len(tr)),
        "n_ev": int(len(ev)),
    }


def run_seq_oof(seqbuilder: SequenceBuilder, fold_rows, *,
                which: str, hp, api: dict, device: str,
                y_rank: np.ndarray, slot_row: np.ndarray) -> tuple:
    """OOF-прогноз одной sequence-модели на фолде (детерминированно).

    Строит Seq ONLY для ``fold_rows["rows"]`` (= tr-first + eval, память
    ограничена), вызывает контрактную ``fit_predict_*_rank``, возвращает
    (pred, meta, t_s).  Calling convention P3: модель получает Seq tr-первыми
    и разделяет по чиcлу строк (``n_tr``), доступному из ``fold_rows``.
    """
    t0 = time.time()
    rows = fold_rows["rows"]
    Seq = seqbuilder.build(rows)                    # (n, L, C) f32 NaN
    n_tr = fold_rows["n_tr"]
    Seq_tr = Seq[:n_tr]
    Seq_pr = Seq[n_tr:]
    y_tr = np.asarray(y_rank, dtype=np.float64)[rows[:n_tr]]
    sl_tr = np.asarray(slot_row, dtype=np.int64)[rows[:n_tr]]
    # честная per-slot cross-секция на predict: slot_of_pr = слоты eval-строк,
    # выровнены с Seq_pr (позиционно; surge_seq индексирует их локально).
    slot_of_pr = None
    if which in ("xlstm", "mamba"):
        slot_of_pr = np.asarray(slot_row, dtype=np.int64)[rows[n_tr:]]
    if which == "xlstm":
        pred, mt = api["fit_predict_xlstm_rank"](
            Seq_tr, y_tr, sl_tr, Seq_pr, hp,
            seeds=api["SEEDS_MLP"], device=device, slot_of_pr=slot_of_pr)
    elif which == "mamba":
        pred, mt = api["fit_predict_mamba_rank"](
            Seq_tr, y_tr, sl_tr, Seq_pr, hp,
            seeds=api["SEEDS_MLP"], device=device, slot_of_pr=slot_of_pr)
    elif which == "agg":
        Agg = api["aggregate_sequence"](Seq)        # (n, C*3)
        pred, mt = api["fit_predict_aggregate_rank"](
            Agg[:n_tr], y_tr, sl_tr, Agg[n_tr:], hp,
            seeds=api["SEEDS_MLP"], device=device)
    else:
        raise ValueError(f"unknown seq model {which!r}")
    return np.asarray(pred, dtype=np.float32), mt, (time.time() - t0)


def seq_model_oof_cv(seqbuilder: SequenceBuilder, fold_infos: list, *,
                     which: str, hp, api: dict, device: str,
                     y_rank: np.ndarray, slot_row: np.ndarray) -> tuple:
    """OOF-скор одной sequence-модели по внешним фолдам (детерминированно).

    ``fold_infos`` — список ``_fold_rows``-словарей (фолды 1..7).  Каждый фолд
    строит свою Seq-подматрицу и освобождает после.  Возвращает
    (oof, metas, t_s) c честным per-fold временем.
    """
    total = 0.0
    oof = np.full(seqbuilder.n, np.nan, dtype=np.float32)
    metas = {}
    for fi in fold_infos:
        fold = int(fi["fold"])
        t0 = time.time()
        pred, mt, _ = run_seq_oof(seqbuilder, fi, which=which, hp=hp, api=api,
                                  device=device, y_rank=y_rank,
                                  slot_row=slot_row)
        oof[fi["ev"]] = np.asarray(pred, dtype=np.float32)
        metas[fold] = {"n_eval": int(fi["n_ev"]),
                       "meta": mt if not isinstance(mt, dict)
                       else {k: v for k, v in mt.items() if k != "seeds"}}
        total += time.time() - t0
    return oof, metas, total


# ---------------------------------------------------------------------------
# вложенный отбор hp + ПОБЕДИТЕЛЯ (xLSTM vs Mamba) на train-части fold 1
# ---------------------------------------------------------------------------

def sequence_selection(seqbuilder: SequenceBuilder, f1: dict, *,
                       y_rank: np.ndarray, slot_row: np.ndarray,
                       api: dict, device: str, seed: int = NESTED_SEED) -> dict:
    """hp xLSTM/Mamba + победитель по внутреннему перслот-ранг. IC (один раз).

    Возвращает hp_xl, hp_mb, репы, победителя (name) и вложенный срез.
    Calling convention P3: ``select_*`` получают Seq по train-строке fold 1
    (``rows1``) и ``tr``/``val`` — ПОЗИЦИИ в нём (локальные индексы).
    """
    rows1 = np.flatnonzero(
        np.asarray(f1["train_mask"], dtype=bool) & np.isfinite(y_rank))
    if len(rows1) < 3:
        raise AssertionError("P3: пустая train-часть внешнего fold 1")
    inner = nested_inner_split(seqbuilder.index, rows1)
    # позиции в rows1 (sorted -> searchsorted) — ПОЗИЦИИ, не глобальные row-id
    tr_pos = np.searchsorted(rows1, inner["tr"])
    val_pos = np.searchsorted(rows1, inner["val"])
    if not np.array_equal(rows1[tr_pos], inner["tr"]) \
            or not np.array_equal(rows1[val_pos], inner["val"]):
        raise AssertionError(
            "nested: tr/val не являются позициями в rows1 (searchsorted mismatch)")

    Seq1 = seqbuilder.build(rows1)
    n1 = len(rows1)
    y1 = np.asarray(y_rank, dtype=np.float64)[rows1]
    sl1 = np.asarray(slot_row, dtype=np.int64)[rows1]

    hp_xl, rep_xl = api["select_xlstm_hyperparams"](
        Seq1, y1, sl1, tr_pos, val_pos, device=device,
        grid=None, seed=seed)
    hp_mb, rep_mb = api["select_mamba_hyperparams"](
        Seq1, y1, sl1, tr_pos, val_pos, device=device,
        grid=None, seed=seed)

    ic_xl = float(rep_xl.get("best_ic") if isinstance(rep_xl, dict) else -np.inf)
    ic_mb = float(rep_mb.get("best_ic") if isinstance(rep_mb, dict) else -np.inf)
    winner = "xlstm" if ic_xl >= ic_mb else "mamba"        # tie -> xlstm
    winner_hp = hp_xl if winner == "xlstm" else hp_mb
    return {
        "inner": {k: v for k, v in inner.items() if k not in ("tr", "val")},
        "hp_xlstm": hp_xl, "rep_xlstm": _stable(rep_xl),
        "hp_mamba": hp_mb, "rep_mamba": _stable(rep_mb),
        "inner_ic_xlstm": round(ic_xl, 6), "inner_ic_mamba": round(ic_mb, 6),
        "winner": winner, "hp_winner": winner_hp,
        "n_fold1_train": int(len(rows1)),
        "nested_fold1_tr_pos": int(len(tr_pos)),
        "nested_fold1_val_pos": int(len(val_pos)),
    }


# ---------------------------------------------------------------------------
# ворота + основной протокол
# ---------------------------------------------------------------------------

def _cov_blend(S, orc, slot_fold, min_fold, lam=LAMBDA):
    b = blend_score(S, orc, lam=lam)
    return np.where((np.asarray(slot_fold, dtype=np.int64)[:, None] >= min_fold)
                    & np.isfinite(b), b, np.nan)


def _bootstrap_delta(name_base, fold_base, name_x, fold_x, folds_used):
    """ΔIC = IC(name_x) − IC(name_base); label в направлении вычитания."""
    return {"pair": f"{name_x} - {name_base}", "folds": folds_used,
            "bootstrap": paired_bootstrap(fold_base, fold_x)}


def run_p3(data: dict, *, api: dict, device: str, smoke: bool = False,
           run_m0b: bool = False, min_fold: int = MIN_FOLD,
           seq_cache_dir: Path | None = None,
           robust_folds: tuple = (MIN_FOLD,)) -> dict:
    """Полный протокол P3 для загруженного датасета (df-c1 или клон).

    ``smoke=True`` (ready=false): n1-референс синтезируется из S_agg
    детерминированным шумом.  Детерминированно (RNG только в парном bootstrap,
    фикс-сед, и в seeded-моделях/стобах с фикс-сидами).
    """
    feature_names = data["feature_names"]
    group = data["group"]
    chans = p3_channel_columns(feature_names, group)       # D1 + каналы
    Xmem = np.asarray(data["X"], dtype=np.float32)
    Xch = np.ascontiguousarray(Xmem[:, chans]).astype(np.float32)

    y_rank = data["y_rank"]
    slot_row = data["slot_row"]
    name_col = data["name_col"]
    n_slots, m_names = data["n_slots"], data["m_names"]
    orc, ret24 = data["orc"], data["ret24"]
    ret24f = np.asarray(ret24, dtype=np.float64)

    seqbuilder = SequenceBuilder(data["index"], Xch)
    if seq_cache_dir is not None:
        seqbuilder = _maybe_seq_cache(seqbuilder, data["index"], Xch,
                                      Path(seq_cache_dir),
                                      key=SEQ_CACHE_KEY(data))
        print(f"[seq-cache] builder: {type(seqbuilder).__name__}")

    folds, trained = make_folds(data["index"])
    slot_fold = slot_fold_map(slot_row, trained)
    slot_year = _slot_year(data["index"], n_slots)

    fold_infos = []
    for f in trained:
        fi = _fold_rows(f, y_rank)
        fi["fold"] = int(f["fold"])
        fold_infos.append(fi)

    # ---- вложенный отбор + победитель (один раз, train-часть fold 1) ------
    f1 = folds[1]
    sel = sequence_selection(seqbuilder, f1, y_rank=y_rank, slot_row=slot_row,
                             api=api, device=device)

    # ---- внешние фолды 1..7 -> OOF конфигов ---------------------------------
    S = {}
    metas, fits = {}, {}
    oof_x, mx, tx = seq_model_oof_cv(
        seqbuilder, fold_infos, which="xlstm", hp=sel["hp_xlstm"],
        api=api, device=device, y_rank=y_rank, slot_row=slot_row)
    S["xlstm"] = build_S(oof_x, slot_row, name_col, n_slots, m_names)
    metas["xlstm"], fits["xlstm"] = mx, tx

    oof_m, mm, tm = seq_model_oof_cv(
        seqbuilder, fold_infos, which="mamba", hp=sel["hp_mamba"],
        api=api, device=device, y_rank=y_rank, slot_row=slot_row)
    S["mamba"] = build_S(oof_m, slot_row, name_col, n_slots, m_names)
    metas["mamba"], fits["mamba"] = mm, tm

    # primary = победитель (по внутреннему IC)
    wfit = {"xlstm": oof_x, "mamba": oof_m}[sel["winner"]]
    S["seq"] = build_S(wfit, slot_row, name_col, n_slots, m_names)

    oof_a, ma, ta = seq_model_oof_cv(
        seqbuilder, fold_infos, which="agg", hp=AGG_HP,
        api=api, device=device, y_rank=y_rank, slot_row=slot_row)
    S["agg"] = build_S(oof_a, slot_row, name_col, n_slots, m_names)
    metas["agg"], fits["agg"] = ma, ta

    # M0b — вне гейта (AMEND-5: снят как не-гейт) — skipped по умолчанию
    if run_m0b:
        raise ValueError("M0b в P3 снят AMEND-5: run_m0b не поддерживается")

    if smoke:
        # smoke/тесты: n1-референс синтезируется из S_agg; реальный frozen-файл
        # не читается (нет зависимости от repo-`.tmp` на CPU-тестах).
        S["n1"] = _synthetic_n1(S["agg"])
        print("[smoke] n1-референс синтезирован из S_agg "
              f"({S['n1'].shape})")
    else:
        S["n1"] = np.load(S_H2_N1)
        if S["n1"].shape != (n_slots, m_names):
            raise AssertionError(
                f"S n1 {S['n1'].shape} != панель {(n_slots, m_names)}")

    # ---- blends + IC (первичное покрытие >= min_fold; ic_full — 1..7) ------
    blends = {}
    for cfg in S:
        blends[cfg] = blend_score(S[cfg], orc, lam=LAMBDA)
    ic_table = {}
    fold_ics_map = {}
    for cfg in S:
        ic_table[cfg] = {
            "ic": rank_ic(_cov_blend(S[cfg], orc, slot_fold, min_fold),
                          ret24f),
            "n_finite_S": int(np.isfinite(S[cfg]).sum()),
        }
        if cfg == "n1":
            # n1 имеет полное покрытие; ic/ic_full считаем 1..7, но в отчёте
            # сверяем 2..7-согласованные fold-IC ниже
            ic_table[cfg]["ic_full"] = rank_ic(blends[cfg], ret24f)
            fold_ics_map[cfg] = {
                k: v for k, v in
                fold_ics(blends[cfg], ret24f, slot_fold, trained).items()
                if k >= min_fold}
        else:
            ic_table[cfg]["ic_full"] = rank_ic(blends[cfg], ret24f)
            fold_ics_map[cfg] = {
                k: v for k, v in
                fold_ics(blends[cfg], ret24f, slot_fold, trained).items()
                if k >= min_fold}
    # n1 fold-к (согласованные 2..7)
    n1_fold_all = fold_ics(blends["n1"], ret24f, slot_fold, trained)
    n1_fold_gated = {k: v for k, v in n1_fold_all.items() if k >= min_fold}

    # ---- ворота (primary = seq) -------------------------------------------
    boot_seq_n1 = paired_bootstrap(n1_fold_gated, fold_ics_map["seq"])
    gates = {"seq_vs_n1": boot_seq_n1,
             "verdict": gate_verdict(ic_table["seq"]["ic"], boot_seq_n1)}

    # ---- устойчивость G2 ---------------------------------------------------
    rg_ics = _robustness_ics(seqbuilder, fold_infos, api, device,
                             sel["winner"], sel["hp_winner"], y_rank,
                             slot_row, orc, ret24f, slot_fold, min_fold,
                             robust_folds=robust_folds)
    rob = robustness_verdict({g["config"]: g["ic"] for g in rg_ics})
    rob["folds_evaluated"] = [int(f) for f in robust_folds]
    bymap = by_year_ic(S["seq"], ret24f, slot_year, slot_fold,
                       min_fold=min_fold)
    byyear = by_year_verdict(bymap)

    # ---- отчётные ΔIC (не ворота) ------------------------------------------
    deltas = {
        "seq_vs_agg": _bootstrap_delta(
            "agg", fold_ics_map["agg"], "seq", fold_ics_map["seq"],
            f"{min_fold}..{N_FOLDS - 1}"),
        "xlstm_vs_mamba": _bootstrap_delta(
            "mamba", fold_ics_map["mamba"], "xlstm", fold_ics_map["xlstm"],
            f"{min_fold}..{N_FOLDS - 1}"),
    }

    ic_table["seq"]["verdict"] = (
        "PASS" if gates["verdict"]["g2"]
        else ("G1" if gates["verdict"]["g1"] else "FAIL"))
    for cfg in ("xlstm", "mamba", "agg"):
        ic_table[cfg]["verdict"] = "component"
    ic_table["n1"]["verdict"] = "reference"

    seq_info = {
        "builder": "SequenceBuilder (per-fold, векторный gather чанками)",
        "L": int(L_SEQ), "C": int(C_SEQ),
        "channels": list(SEQ_CHANNELS),
        "n_total_rows": int(seqbuilder.n),
        "bytes_per_row": int(L_SEQ * C_SEQ * 4),
        "full_gb": round(seqbuilder.n * L_SEQ * C_SEQ * 4 / 2 ** 30, 2),
        "check_per_name_peaks": "per-fold подматрицы; пик ~ размер фолда",
        "cache_dir": str(seq_cache_dir) if seq_cache_dir is not None else None,
        "note": "контекст — бары строго раньше текущего (своё имя, day/hour); "
                "eval-фолд может использовать более ранние бары того же фолда "
                "(каузально, AMEND-5)",
    }

    return {
        "dataset": data["ds"],
        "channels": list(SEQ_CHANNELS),
        "seq_info": seq_info,
        "ic_table": ic_table,
        "fold_ics": {cfg: {k: round(float(v), 4)
                           for k, v in fold_ics_map[cfg].items()}
                     for cfg in S},
        "gates": gates,
        "robustness": {"grid": rob, "by_year": byyear},
        "deltas": deltas,
        "nested": {kk: vv for kk, vv in sel.items()},   # hp/победитель заморожены
        "models": metas,
        "fit_time_s": {k: round(v, 1) for k, v in fits.items()},
        "S": S,
    }


def _slot_year(index: pd.DataFrame, n_slots: int) -> np.ndarray:
    sy = np.full(n_slots, 0, dtype=np.int64)
    sy[index["slot_row"].to_numpy(dtype=np.int64)] = \
        index["day"].dt.year.to_numpy(dtype=np.int64)
    return sy


def _robustness_ics(seqbuilder, fold_infos, api, device, winner, hp,
                    y_rank, slot_row, orc, ret24f, slot_fold, min_fold,
                    robust_folds=(MIN_FOLD,)):
    """IC каждого конфига robustness-сетки (победитель модели).

    AMEND-6 (осуществимость, пре-рег до прогона): сетка оценивается на
    ``robust_folds`` — по умолчанию только fold 2 (самый ранний внешний фолд,
    прокси из-за GPU-бюджета; полный ×6-фолдовый вариант не влезает в лимит).
    Многолетность покрывает ``by_year_ic`` по winner S (без доп. фитов).
    """
    fit = api["fit_predict_xlstm_rank"] if winner == "xlstm" \
        else api["fit_predict_mamba_rank"]
    out = []
    n_slots = int(slot_row.max()) + 1
    m_names = int(seqbuilder.index["name_col"].max()) + 1
    name_col = seqbuilder.index["name_col"].to_numpy(dtype=np.int64)
    for cfg in robustness_grid_configs(hp):
        oof = np.full(seqbuilder.n, np.nan, dtype=np.float32)
        for fi in fold_infos:
            if fi["fold"] not in robust_folds:
                continue
            Seq = seqbuilder.build(fi["rows"])
            n_tr = fi["n_tr"]
            rows = fi["rows"]
            y_tr = np.asarray(y_rank, dtype=np.float64)[rows[:n_tr]]
            sl_tr = np.asarray(slot_row, dtype=np.int64)[rows[:n_tr]]
            pred, _ = fit(Seq[:n_tr], y_tr, sl_tr, Seq[n_tr:], cfg["hp"],
                          seeds=cfg["seeds"], device=device,
                          slot_of_pr=np.asarray(
                              slot_row, dtype=np.int64)[rows[n_tr:]])
            oof[fi["ev"]] = np.asarray(pred, dtype=np.float32)
        S_cfg = build_S(oof, slot_row, name_col, n_slots, m_names)
        ic = rank_ic(_cov_blend(S_cfg, orc, slot_fold, min_fold), ret24f)
        out.append({"config": cfg["name"], "ic": float(ic)})
    return out


# ---------------------------------------------------------------------------
# отчёт
# ---------------------------------------------------------------------------

def _payload_p3(report: dict) -> tuple:
    """payload, стабильный между RERUN: исключаем gpu (VRAM дрожит) +
    rerun_failed (артефакт сравнения) — как P2."""
    return _payload_p2(report)


def write_reports_p3(report: dict, out_stem: Path) -> None:
    payload, sha = _payload_p3(report)
    report["payload_sha256"] = sha
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    (out_stem.parent / f"{out_stem.name}.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_stem.parent / f"{out_stem.name}.payload.json").write_text(
        json.dumps(payload, sort_keys=True, ensure_ascii=False, indent=2),
        encoding="utf-8")
    run_json = dict(report.get("run") or {})
    run_json["gpu"] = report.get("gpu") or {}
    run_json["manifest_sha"] = {
        f: report["input_sha"][f] for f in report.get("input_sha", {})}
    (out_stem.parent / f"{out_stem.name}.run.json").write_text(
        json.dumps(run_json, ensure_ascii=False, indent=2), encoding="utf-8")


def compare_runs_ok_p3(Ss: dict, other_stem: Path, ic_table: dict) -> dict:
    """D2 (ерез p2): RERUN-сверка + флаг ok (exit != 0 при mismatch)."""
    return compare_runs_ok(Ss, other_stem, ic_table)


def make_synthetic_clone_p3(out: Path, *, n_names: int = 24, n_days: int = 384,
                            hours=(10, 11, 12, 13), seed: int = 42) -> Path:
    """P3-клон: тот же генератор P1, но с бОльшим ``n_days`` (как P2).

    Вложенный отбор требует, чтобы inner-val (последние ~20 % торг-дней
    train-части внешнего fold 1) имел > embargo_own=24 own-баров на имя:
    n_days=384 -> inner-val ~10 дн x 4 ч = 40 баров/имя > 24.  READY=false.
    """
    return make_synthetic_clone(out, n_names=n_names, n_days=n_days,
                                hours=hours, seed=seed)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="SURGE P3 — sequence-модели df-c1")
    ap.add_argument("--out", default=str(ROOT / "reports/surge-p3-20261225-real-a"))
    ap.add_argument("--dataset", default=None,
                    help="путь к df-c1 (по умолчанию "
                         "data/processed/datasets/df-c1-20261225)")
    ap.add_argument("--synthetic", action="store_true",
                    help="принудительно синтетический клон (.tmp/df-c1-synth-p3)")
    ap.add_argument("--synthetic-dir", default=str(SYNTH_DIR_P3))
    ap.add_argument("--stub-models", action="store_true",
                    help="детерминированные test-doubles контракта surge_seq "
                         "(только smoke/тесты; в отчёте models_api: stub)")
    ap.add_argument("--device", default=None,
                    help="'gpu' (fail-fast) | 'cpu' (явно); default: gpu если df-c1 есть, иначе cpu")
    ap.add_argument("--seq-cache", default=None,
                    help=f"директория кэша полного Seq [N,L,C] "
                         f"(по умолчанию off; рекомендуемое место: "
                         f"{SEQ_CACHE_DIR.name} в .tmp/)" )
    ap.add_argument("--compare", default=None,
                    help="другое out-stem для RERUN-сверки "
                         "(канон == RERUN; mismatch -> exit!=0)")
    ap.add_argument("--verify-canon-table", action="store_true",
                    help="сверка λ→IC таблицы с каноном P0 на df-h1 + H2-n1 S")
    args = ap.parse_args(argv)
    out_stem = Path(args.out)
    t0 = time.time()

    canon_ver = None
    if args.verify_canon_table:
        canon_ver = verify_canon_ic_table()

    # ---- выбор датасета (как P2, но свой scratch-клон) ---------------------
    if args.dataset:
        ds = Path(args.dataset)
    elif args.synthetic:
        ds = Path(args.synthetic_dir)
    else:
        ds = DS_REAL if (DS_REAL / "manifest.json").exists() else SYNTH_DIR_P3
    ready = bool(ds == DS_REAL and (ds / "manifest.json").exists())
    if ds == SYNTH_DIR_P3:
        make_synthetic_clone_p3(ds)              # свежий scratch (READY=false)
    elif not (ds / "manifest.json").exists():
        raise FileNotFoundError(f"dataset отсутствует: {ds}")

    device = args.device or ("gpu" if ready else "cpu")
    if device not in ("gpu", "cpu"):
        raise ValueError(f"bad device {device}")
    if device == "gpu":
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError(
                "device='gpu' запрошен, но CUDA недоступна (RULES 6); "
                "тихий переход на CPU запрещён")

    api = _resolve_model_api(use_stub=bool(args.stub_models))
    api_kind = "stub" if args.stub_models else "surge_seq"

    seq_cache_dir = None
    if args.seq_cache and ready:
        seq_cache_dir = Path(args.seq_cache)
        seq_cache_dir.mkdir(parents=True, exist_ok=True)

    data = load_dataset(ds)
    res = run_p3(data, api=api, device=device, smoke=not ready,
                 seq_cache_dir=seq_cache_dir, robust_folds=(MIN_FOLD,))
    Ss = res.pop("S")

    run = {
        "run_id": out_stem.name, "wave": WAVE, "trial": TRIAL,
        "dataset": data["ds"], "ready": bool(ready),
        "synthetic": bool(not ready), "device": device,
        "models_api": api_kind,
        "n1_reference": ("synthetic" if not ready else "frozen-h2"),
        "seeds": {"nested": NESTED_SEED,
                  "mlp": list(api["SEEDS_MLP"]),
                  "bootstrap": BOOT_SEED},
        "git_sha": _git_sha(),
        "nested": {"seed": NESTED_SEED, "tr_frac": NESTED_TR_FRAC,
                   "purge_own": NESTED_PURGE, "embargo_own": NESTED_EMBARGO,
                   "coverage": "train-часть внешнего fold 1; winner по inner IC",
                   "fold_coverage": f"{MIN_FOLD}..{N_FOLDS - 1}"},
        "fit_time_s": res["fit_time_s"],
    }

    report = {
        "plan": PLAN, "wave": WAVE, "trial": TRIAL, "amend": AMEND,
        "ready": bool(ready), "dataset": data["ds"], "models_api": api_kind,
        "generated_utc": pd.Timestamp.now(tz="UTC").isoformat(),
        "elapsed_s": round(time.time() - t0, 1),
        "input_sha": {f: data["manifest"]["files"][f]["sha256"]
                      for f in data["manifest"].get("files", {})},
        "manifest_payload_sha256": data["manifest"].get("payload_sha256"),
        "params": {
            "lambda": LAMBDA, "min_names": MIN_NAMES, "orc": ORC_TARGET,
            "ret24": RET24_TARGET, "n_folds": N_FOLDS,
            "purge_own": PURGE_OWN, "embargo_own": EMBARGO_OWN,
            "bootstrap_B": BOOT_B, "bootstrap_seed": BOOT_SEED,
            "g1_gate": G1_GATE, "g2_gate": G2_GATE,
            "min_fold": MIN_FOLD, "L_seq": L_SEQ, "C_seq": C_SEQ,
            "seq_channels": list(SEQ_CHANNELS),
            "agg_hp": AGG_HP, "robust_n": ROBUST_N_CONFIGS,
            "robust_pass_n": ROBUST_PASS_N,
            "robust_folds": list((MIN_FOLD,)),
            "years": list(YEARS), "min_year_slots": MIN_YEAR_SLOTS,
            "device": device,
        },
        "seq_info": res["seq_info"],
        "channels": res["channels"],
        "ic_table": res["ic_table"],
        "fold_ics": res["fold_ics"],
        "gates": _stable(res["gates"]),
        "robustness": _stable(res["robustness"]),
        "deltas": _stable(res["deltas"]),
        "nested": _stable(res["nested"]),
        "winner": res["nested"].get("winner"),
        "models": res["models"],
        "fit_time_s": res["fit_time_s"],
        "canon_table": canon_ver,
        "run": run,
        "gpu": _gpu_info(),
    }
    exit_code = 0
    if args.compare:
        other = Path(args.compare)
        res_cmp = compare_runs_ok_p3(Ss, other, res["ic_table"])
        report["rerun"] = res_cmp["compare"]
        if not res_cmp["ok"]:
            report["rerun_failed"] = True
            exit_code = 2                # D2 (ADR-0053): fail-fast при расхождении

    write_reports_p3(report, out_stem)
    np.savez(out_stem.parent / f"{out_stem.name}.S.npz",
             **{k: v for k, v in Ss.items()})
    # D2 (ADR-0053): байтовое равенство payload также обязательно
    if args.compare:
        orep_path = Path(args.compare).parent / f"{Path(args.compare).name}.json"
        opayload_sha = None
        if orep_path.exists():
            orep = json.loads(orep_path.read_text(encoding="utf-8"))
            opayload_sha = orep.get("payload_sha256")
        payload_eq = (opayload_sha is None) or \
            (opayload_sha == report.get("payload_sha256"))
        if not payload_eq:
            report["rerun_failed"] = True
            exit_code = 2
            print(f"[D2] payload_sha256 mismatch: {opayload_sha} (other) vs "
                  f"{report['payload_sha256']} (current) — fail-fast exit=2")
    build_md(report, out_stem, ready)

    print(json.dumps({
        "payload_sha256": report["payload_sha256"],
        "ready": bool(ready), "dataset": data["ds"],
        "models_api": api_kind, "device": device,
        "winner": report["winner"],
        "ic": {k: v["ic"] for k, v in res["ic_table"].items()},
        "gates": report["gates"]["verdict"],
        "robustness": report["robustness"],
        "deltas": {k: v["bootstrap"]["delta_ic"]
                   for k, v in res["deltas"].items()},
        "canon_table": (canon_ver or {}).get("overall"),
        "rerun_ok": (report.get("rerun") or {}).get("fail_fast", None) is False
                    or args.compare is None,
        "fit_time_s": res["fit_time_s"],
    }, ensure_ascii=False))
    return exit_code


def build_md(report: dict, out_stem: Path, ready: bool) -> None:
    L = []
    L.append(f"# SURGE P3 — sequence-модели xLSTM vs Mamba 120×8 + aggregate-абляция "
             f"({TRIAL}, {AMEND})")
    L.append("")
    L.append(f"- **Ready:** `{str(ready).lower()}` — {report['dataset']}"
             f" · **models_api:** `{report['models_api']}`")
    L.append(f"- **payload_sha256:** `{report['payload_sha256']}`")
    L.append(f"- **generated_utc:** {report['generated_utc']} · **elapsed_s:** "
             f"{report['elapsed_s']}")
    L.append("")
    L.append("## Параметры (пре-рег, заморожены)")
    L.append("")
    L.append("| параметр | значение |")
    L.append("|---|---|")
    for k in sorted(report["params"]):
        L.append(f"| {k} | {json.dumps(report['params'][k], ensure_ascii=False)} |")
    L.append("")
    L.append("## Каналы Seq (порядок фиксирован, group=base)")
    L.append("")
    L.append("| канал | колонка |")
    L.append("|---|---|")
    for c in report["channels"]:
        L.append(f"| {c} | {c} |")
    L.append("")
    L.append("## Sequence-построение (AMEND-5, lookahead-страж)")
    L.append("")
    si = report["seq_info"]
    L.append(f"- **builder:** {si['builder']}")
    L.append(f"- L={si['L']}, C={si['C']}, полный тензор {si['full_gb']} ГБ; "
             f"сборка per-fold подматрицами (пик ~ фолд, не весь тензор).")
    L.append("- **Каузальность:** контекст = бары строго раньше текущего того же "
             "имени (day/hour <); тест-сегмент (day > VAL_END) не читался "
             "(assert в load + SequenceBuilder).")
    L.append(f"- **cache_dir:** {si['cache_dir'] or 'off'}")
    L.append("")
    L.append("## Вложенный отбор hp + победитель (xLSTM vs Mamba; train-часть fold 1)")
    L.append("")
    nst = report["nested"]
    L.append(f"- inner: `{json.dumps(nst['inner'], ensure_ascii=False)}`")
    L.append(f"- hp_xlstm: `{json.dumps(nst['hp_xlstm'], ensure_ascii=False)}` "
             f"(inner IC {nst['inner_ic_xlstm']})")
    L.append(f"- hp_mamba: `{json.dumps(nst['hp_mamba'], ensure_ascii=False)}` "
             f"(inner IC {nst['inner_ic_mamba']})")
    L.append(f"- **winner:** `{nst['winner']}` (primary; по best inner IC — "
             f"pre-рег AMEND-5, пост-hoc выбор после чисел запрещён)")
    L.append("")
    L.append("## IC конфигов (покрытие фолдов ≥ %d; ic_full — 1..7)"
             % MIN_FOLD)
    L.append("")
    L.append("| конфиг | IC | IC_full | n_finite_S | вердикт |")
    L.append("|---|---:|---:|---:|---|")
    for k, v in report["ic_table"].items():
        full = v.get("ic_full")
        full_s = "—" if full is None else f"{full}"
        L.append(f"| {k} | {v['ic']} | {full_s} | {v['n_finite_S']} "
                 f"| {v.get('verdict','')} |")
    L.append("")
    L.append("## Ворота (primary = S_seq)")
    L.append("")
    gv = report["gates"]["verdict"]
    L.append(f"- IC(S_seq) = **{report['ic_table']['seq']['ic']}** "
             f"(G1 ≥ {report['params']['g1_gate']} → **{gv['g1']}**)")
    bt = report["gates"]["seq_vs_n1"]
    L.append(f"- S_seq vs n1: ΔIC = **{bt['delta_ic']}** "
             f"CI [{bt['ci_lo']}, {bt['ci_hi']}] "
             f"(B={report['params']['bootstrap_B']}) · "
             f"IC ≥ {report['params']['g2_gate']} → **{gv['g2_ic_ok']}** "
             f"· CI ∌ 0 → **{gv['ci_excludes_zero']}**")
    L.append(f"- **G1: {gv['g1']} · G2: {gv['g2']}**")
    L.append("- **Устойчивость G2** (доп.):")
    rb = report["robustness"]["grid"]
    L.append(f"  - сетка {rb['total']} конфигов: IC ≥ {rb['threshold']} в "
             f"**{rb['n_pass']}/{rb['total']}** (треб. ≥ {rb['pass_n']}) → "
             f"**{rb['rob_g2_pass']}**")
    for r in rb["rows"]:
        L.append(f"      · {r['config']}: {r['ic']} (pass={r['pass']})")
    by = report["robustness"]["by_year"]
    L.append(f"  - годовой raw IC (покрытие ≥ {MIN_FOLD}; blend НЕ применяется):")
    for y, v in by["per_year"].items():
        ic_s = "n/a" if v["n_slots"] == 0 else v["ic"]
        L.append(f"      · {y}: IC {ic_s}, n_slots {v['n_slots']}")
    Lappend_note = "  - present_years: %s; not_covered: %s; sparse: %s; " \
                   "all_present_positive: %s → **%s**" % (
                       by["present_years"], by["not_covered"],
                       by["sparse_years"], by["all_present_positive"],
                       by["pass"])
    L.append(Lappend_note)
    L.append("  - **Ограничение (зафиксировано):** покрытие S_seq = фолды 2..7; "
             "год 2019 лежит целиком в фолдах 0–1 (warm-up + резерв вложенного "
             "отбора), поэтому для primary структуно недоступен — оценка по "
             "присутствующим годам.")
    L.append("")
    L.append("## Отчётные ΔIC (не ворота)")
    L.append("")
    L.append("| пара | ΔIC | CI 2.5–97.5 % | CI∌0 | folds |")
    L.append("|---|---:|---|---|---|")
    for k, v in report["deltas"].items():
        b = v["bootstrap"]
        ci_excl = b["ci_lo"] > 0 or b["ci_hi"] < 0
        L.append(f"| {v['pair']} ({k}) | **{b['delta_ic']}** | "
                 f"[{b['ci_lo']}, {b['ci_hi']}] | {ci_excl} | {v['folds']} |")
    L.append("")
    if report.get("canon_table"):
        ct = report["canon_table"]
        L.append("## Сверка метода с каноном P0 (λ→IC таблица)")
        L.append("")
        L.append("| λ | ожид. | измер. | pass |")
        L.append("|---|---:|---:|---|")
        for r in ct["rows"]:
            L.append(f"| {r['lambda']} | {r['ic_exp']} | {r['ic_measured']} "
                     f"| {r['pass']} |")
        L.append(f"- overall: **{ct['overall']}**")
        L.append("")
    L.append(f"- **Run.json:** {json.dumps(report['run'], ensure_ascii=False)}")
    L.append(f"- **GPU:** {json.dumps(report.get('gpu') or {}, ensure_ascii=False)}")
    L.append("- **Reproduce:** `$env:PYTHONPATH=\\\"src;scripts\\\"; "
             ".\\\\scripts\\\\run.ps1 scripts/diag/surge_p3_20261225.py "
             f"--out reports/{out_stem.name}` (+ `--compare` <другое-stem> для RERUN; "
             "smoke на синтетике — `--stub-models`)")
    (out_stem.parent / f"{out_stem.name}.md").write_text("\n".join(L) + "\n",
                                                         encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
