r"""D2 (PLAN-20270101 «FULL-STACK», ADR-0095 → D2) — кастомная модель на 1m-входе.

Пре-рег: T-20270101-D2 (docs/experiments/TRIALS.md, аддитив ДО кода).

Цель D2 (диагностика, не кандидат, n_test=0): D1/ADR-0095 закрыт честным FAIL —
GBDT-rank на скалярных 90 фичах G1 не извлёк edge (ΔIC24 vs G1 −0.0131, книга
worsens). Гипотеза D2: 1m-информация информативна (B2/ADR-0094), но агрегация в
скаляры исчерпана — нужна кастомная модель, обучаемая НА сыром 1m-входе напрямую:
per-name TCN-энкодер минутного окна часа слота + set-attention по именам слота
(архитектура извлечения, не новый источник сигнала).

  * 1m-вход: Xseq = float16 memmap (23174, 247, 60, 6) ``.tmp/d2-20270101/X.dat``,
    каналы n4b (ret_1m / log_level / range_f / minute / vol_log / valid на индексе 5);
    окно = минутные бары часа слота (day,hour), ≤60, хронологически, left-pad нулями
    (valid=0); див-аджаст баров oa/ha/la/ca/va = × ``_F_per_bar`` (тот же же базис B2).
  * Цель: per-slot ``rank_pct_h24`` (net) — ровно тот же аддитив D1 (кэш
    ``.tmp/d1-20270101/y_rank.f32.npy``), build_y_matrix (n_slots, 247).
  * Модель/обучение (frozen, прототип g8_n4b — реюз, без подстройки):
    SetTransformer (C=6, d_emb=64, heads=4, n_blocks=2, k=5, dil=(1,2)); loss =
    rank softplus + 1.0·pinball(q10/q50/q90) + 0.5·turnover; AdamW lr=3e-4, wd=1e-5,
    clip 1.0, batch=32, epochs≤30, ES на stop (patience=6), per-fold per-name z-PIT,
    bf16 AMP, детерминизм; fold 1..7 OOF (frozen purge/embargo 8/24); **5 сидов
    (20270101..20270105) → ансамбль OOF**.
  * Судья: парная ΔIC24 D2 vs G1 (t > 1.65 И одностор. 95 % lo > 0 И ≥5/7 лет —
    формула T-20270101-D1/B2) + ΔEV-книга судьи v6 (k4/H24, патч VAL_END 2025-12-02,
    n_test=0 аудит) — справка.
  * Контракт-вердикт: ΔIC CI>0 и/или улучшение книги vs G1 → база для C1/E1;
    D2 ≤ G1 по обоим метрам → маршрут C1 или каденция 30m/15m (число, не стоп).

Инварианты: панель B1 ≤ 2025-12-02; сплит/фолды ADR-0090; оценки dividend-adjusted
(ADR-0071); `test` не читается (n_test=0); ворота/риск-лимиты не меняются. GPU
обязателен (require_cuda fail-fast, RULES §6); одна GPU-очередь (этот скрипт GPU
не запускает — прогон у оркестратора).

Дизайн-ревью D2 (коммит db1dcf7, пункты 1–5):
  1. C1-контракт окна: бары РОВНО часа/дня слота (hour==slot_hour, day==slot_day;
     нет hour>slot_hour/следующего дня) — выборка по точному ключу + per-cell assert;
     бар с close==close слота включён as-of (ровно один); >60 баров → последние 60
     (right-align); нехватка — left-pad нулями, valid=0.
  2. C2-ловушка: g6.VAL_END/DAY = 2025-12-02 ДО read_1m (иначе молча обрезка
     2025-05..12 → пустые окна) + assert панели ≤ VAL_END_B1.
  3. Q1: ret_1m по ВСЕЙ дневной серии имени ДО нарезки окна (shift(1) внутри дня) —
     первый бар дня → 0+valid=0, NaN→0; первый бар часа слота несёт истинный ret.
  4. I1/Q3: скоры keep=False конечны (n4b head через constant prior от market-токена,
     NaN не вводится — симметрия руке G1); метрика keep=False + <20/≥20 баров в отчёте;
     assert'ы после сборки (≥1 валидная ячейка; NaN→0 в валидных ячейках каналов 0..4).
  5. Порядок/ансамбль: fold_stats_fit только по fit-rows (реюз n4b); per-seed
     oof→G_seed→IC_seed; G_D2 = cs_center(build_g_matrix(mean(oof_seed))); разбивка
     ΔIC по годам в отчёте.

Запуск:
    .\scripts\run.ps1 scripts\diag\d2_1m_set_attention_20270101.py --only-data   (без GPU)
    .\scripts\run.ps1 scripts\diag\d2_1m_set_attention_20270101.py --seeds 5     (полный)
    .\scripts\run.ps1 scripts\diag\d2_1m_set_attention_20270101.py --smoke        (GPU, НЕ самим)
    ... --only-data --limit 3                                                    (CPU-смоук)
    ... --mock-g1                                                                (debug plumbing)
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
import scipy.stats as _scs

ROOT = Path(__file__).resolve().parents[2]
for _p in ("src", "scripts", "scripts/diag"):
    if str(ROOT / _p) not in sys.path:
        sys.path.insert(0, str(ROOT / _p))

import b1_lake_panel_20270101 as b1                  # noqa: E402  (VAL_END_B1, ensure_panel)
import b2_book_20270101 as b2book                    # noqa: E402  (book(), build_p_ctx(), by_year())
import b2_feature_groups_20270101 as b2fg            # noqa: E402  (ensure_panel/build_cv/ic_vector/paired_by_year/...)
import g5_target_train_20261230 as g5t               # noqa: E402  (cs_center, nvidia_smi)
import g6_dataset_20261230 as g6                     # noqa: E402  (read_1m, build_F_day, _F_per_bar, VAL_END)
from nn_robot.data import hg_d0_stats as d0s         # noqa: E402  (forward_own_returns)


SEED = 20270101
TICKET = "T-20270101-D2"
CACHE = ROOT / ".tmp" / "d2-20270101"
B2_CACHE = ROOT / ".tmp" / "b2-20270101"
D1_CACHE = ROOT / ".tmp" / "d1-20270101"
REPORT_STEM = ROOT / "reports" / "d2-1m-set-att-20270101"
H = 24
WARMUP = b2fg.WARMUP_SLOTS            # 60 (разогрев IC)
T = 60                                # минутное окно часа слота (максимум)
C = 6                                 # каналы n4b: ret/log_level/range_f/minute/vol_log/valid
VALID_CH = 5
MIN_SPEARMAN_NAMES = 2          # минимум конечных имён в пер-бакетном IC (spearman ≥2)
CHANNELS = ["ret_1m", "log_level", "range_f", "minute", "vol_log", "valid"]
VAL_END_MSK = "2025-12-02 23:59:59"   # cut read_1m == B1 последний лабельный день
# frozen HP (прототип g8_n4b, строки 428-465; без подстройки — пре-рег T-20270101-D2)
D2_HP = dict(batch=32, d_emb=64, lr=3e-4, epochs=30, patience=6, lam_q=1.0, lam_t=0.5)
ARCH = ("SetTransformer(C=6,d_emb=64,heads=4,n_blocks=2,k=5,dil=(1,2)): "
        "TokenEncoder=TCN(bf16) → name-token(masked mean+max) + market-token(EW по "
        "имёнам слота) → 2× SetAttentionBlock(248 токенов) → head point/q10/q50/q90")
LOSS = "rank softplus (по соседям y) + 1.0·pinball(q10/q50/q90) + 0.5·turnover (n4b)"
FROZEN_N4B = "прототип scripts/diag/g8_n4b_train_eval_20261230 (реюз, без подстройки HP)"

_n4b_mod = None


def _n4b():
    """Ленивый импорт g8_n4b_train_eval (не грузит его top-level для --only-data;
    torch всё равно тянется транзитивно через b2fg→g5t — на числа не влияет)."""
    global _n4b_mod
    if _n4b_mod is None:
        spec = importlib.util.spec_from_file_location(
            "g8_n4b_train_eval_20261230", str(ROOT / "scripts/diag/g8_n4b_train_eval_20261230.py"))
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        assert spec.loader is not None
        spec.loader.exec_module(mod)
        _n4b_mod = mod
    return _n4b_mod


def git_rev() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(ROOT),
                                       stderr=subprocess.DEVNULL).decode().strip()[:12]
    except Exception:  # noqa: BLE001
        return "unknown"


def sha256_file(path: Path) -> str:
    """SHA256 потоками (не грузит 4 ГБ в память)."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# A. окна 1m (CPU, детерминировано, float64 до записи float16)
# ---------------------------------------------------------------------------

def _qa_smoke(X: np.memmap, n_valid_ok: int) -> dict:
    """Полный контроль построенного (смоук, малый файл): finite в valid-ячейках,
    доля valid-баров, min/max каналов."""
    valid = np.asarray(X[..., VALID_CH] > 0.5)
    n_valid = int(valid.sum())
    assert n_valid == n_valid_ok, f"valid счётчик рассошёлся: scan {n_valid} vs {n_valid_ok}"
    cells = np.asarray(X[..., :5], dtype=np.float32)[valid]
    assert np.isfinite(cells).all(), "Xseq имеет non-finite значение в valid-ячейках"
    share = float(n_valid) / float(np.prod(valid.shape))
    assert share > 0.0, "доля valid-баров == 0"
    print(f"[d2-qa] valid={n_valid} share={share:.6f} "
          f"min={float(cells.min()):.6f} max={float(cells.max()):.6f} "
          f"n_nan_valid={int(np.isnan(cells).sum())}",
          flush=True)
    return {"n_valid": n_valid, "valid_share": round(share, 6),
            "n_nan_in_valid_cells": int(np.isnan(cells).sum()),
            "min_chans": round(float(cells.min()), 6),
            "max_chans": round(float(cells.max()), 6)}


def scan_window_attributes(X: np.memmap) -> dict:
    """Полный проход Xseq (по слотам, в память по одному слоту): (I1/Q3) доля
    keep=False окон (нет ни одного валидного бара — пустой (слот,имя)) — среднее по
    слотам; доли окон с числом баров <20 против ≥20 (паритет G1 MIN_ROWS=20);
    assert: в валидных ячейках каналов 0..4 не остаётся NaN (0 вместо NaN).
    Скоры пустых (keep=False) окон у n4b конечны (head с constant prior от
    market-токена, NaN не вводится) — см. отчёт (п.4 дизайн-ревью)."""
    n_slots, n_names = int(X.shape[0]), int(X.shape[1])
    keep_false_frac = np.empty(n_slots, dtype=np.float64)
    lt20 = ge20 = n_valid_cells = 0
    N = np.zeros((n_slots, n_names), dtype=np.uint8)   # число баров окна (I2)
    for s in range(n_slots):
        w = np.asarray(X[s], dtype=np.float16)          # (n_names, T, C)
        v = w[:, :, VALID_CH] > 0.5
        nb = v.sum(axis=1)
        N[s, :] = nb
        keep_false_frac[s] = float((nb == 0).sum()) / n_names
        lt20 += int(((nb > 0) & (nb < 20)).sum())
        ge20 += int((nb >= 20).sum())
        n_valid_cells += int(nb.sum())
        bad = int((~np.isfinite(w[:, :, :5][v])).sum())
        assert bad == 0, f'Xseq слот {s}: NaN/Inf в валидных ячейках каналов 0..4'
    np.save(CACHE / "nbars.u8.npy", N)
    n_wins = n_slots * n_names
    ws = {
        "keep_false_names_per_slot_avg": round(float(np.mean(keep_false_frac)), 6),
        "win_lt20_share": round(float(lt20) / n_wins, 6),
        "win_ge20_share": round(float(ge20) / n_wins, 6),
        "win_lt20": int(lt20), "win_ge20": int(ge20),
        "n_valid_cells": int(n_valid_cells),
        "nbars_cache": "nbars.u8.npy",
        "n_slots": int(n_slots), "n_names": int(n_names),
    }
    print(f"[d2-scan] keep_false/слот avg={ws['keep_false_names_per_slot_avg']} "
          f"lt20={ws['win_lt20_share']} ge20={ws['win_ge20_share']} "
          f"n_valid={ws['n_valid_cells']}", flush=True)
    return ws


def build_windows(pr: dict, df: pd.DataFrame, slot_arr: np.ndarray, col_arr: np.ndarray,
                  out_path: Path, *, limit: int | None = None) -> dict:
    """Xseq = float16 memmap (n_slots, n_names, T, 60, 6) из raw-1m (CPU).

    Пара каналов (порядок n4b, valid на индексе 5):
      0 ret_1m   = ln(Ca_t) − ln(Ca_{t−1}) по всей дневной серии имени
                   (первый бар дня → 0, valid=0 на этом баре) · NaN → 0
      1 log_level= ln(Ca)                      · NaN → 0
      2 range_f  = (Ha−La)/Ca                  · NaN → 0
      3 minute   = minute_of_day/1000          (всегда конечен)
      4 vol_log  = ln(1+v)                     · NaN → 0
      5 valid    = 1 если все 5 каналов конечны и бар принадлежит часу слота
    Окно слота (day,hour) = минутные бары часа, ≤60, хронологически; нехватка —
    left-pad нулями (valid=0). Див-аджаст oa/ha/la/ca = o/h/l/c × _F_per_bar(day)
    и va = val×Fbar — тот же adjusted-базис, что b2.build_g1_rows (F из pr).
    Детерминизм: float64 арифметика до записи float16; без RNG/shuffle.
    Возвращает meta-дикт (channels/T/C/dtype/shape/n_slots/n_names/VAL_END/size/
    sha256/elapsed; при ``limit`` — partial=True).
    """
    t0 = time.time()
    g6.VAL_END = pd.Timestamp(VAL_END_MSK)
    g6.VAL_END_DAY = pd.Timestamp("2025-12-02").date()
    g6.MIN_ROWS = 20                            # не влияет на read_1m (конвенция B2)
    panel = pr["panel_adj"]
    n_slots = int(panel.n)
    secids = [str(s) for s in pr["secids"]]
    n_names = len(secids)
    col_of = {s: i for i, s in enumerate(secids)}
    shape = (n_slots, n_names, T, C)
    print(f"[d2-windows] shape={shape} dtype=float16 "
          f"size={int(np.prod(shape) * 2 / 1e9)} ГБ (memmap {out_path})", flush=True)

    X = np.memmap(out_path, dtype=np.float16, mode="w+", shape=shape)
    X[:] = 0                                    # обязат. инициализация: все valid=0
    X.flush()

    F_rank, date_to_rank = g6.build_F_day(pr)   # (n_rank_days, n_names) + date→rank

    names_all, first_pos_all = np.unique(df["secid"].to_numpy(), return_index=True)
    names = names_all[:limit] if limit is not None else names_all
    num = int(len(names))
    first_pos = list(first_pos_all)             # полный список: границы ВСЕХ блоков
    lo_of = [int(first_pos[i]) for i in range(num)]
    hi_of = [int(first_pos[i + 1]) if i + 1 < len(first_pos) else int(len(df))
             for i in range(num)]
    sl_day = df["day"].to_numpy(dtype="datetime64[D]")       # день слота (векторно)
    sl_hour = df["hour"].to_numpy(dtype=np.int64)

    n_valid_ok = 0
    n_written = 0
    for i, name in enumerate(names):
        col = col_of[str(name)]
        d = g6.read_1m(str(name))
        if d is None or len(d) == 0:
            print(f"[d2 {i+1}/{len(names)}] {name}: NO 1m", flush=True)
            continue
        Fbar = g6._F_per_bar(pd.to_datetime(d["day"]), F_rank, col, date_to_rank)
        o = np.asarray(d["o"], dtype=np.float64)
        h = np.asarray(d["h"], dtype=np.float64)
        l = np.asarray(d["l"], dtype=np.float64)
        c = np.asarray(d["c"], dtype=np.float64)
        v = np.asarray(d["v"], dtype=np.float64)
        oa, ha, la, ca = o * Fbar, h * Fbar, l * Fbar, c * Fbar
        day_np = np.array([np.datetime64(pd.Timestamp(x), "D") for x in d["day"]],
                          dtype="datetime64[D]")
        hour_np = d["hour"].to_numpy(dtype=np.int64)
        # --- каналы (float64; канал 0 — сдвиг по ВСЕЙ дневной серии имени) ----
        dcode, _duniq = pd.factorize(pd.to_datetime(d["day"]))
        prev_ca = pd.Series(ca).groupby(dcode).shift(1).to_numpy()
        ok_prev = (np.isfinite(prev_ca) & (prev_ca > 0.0)
                   & np.isfinite(ca) & (ca > 0.0))
        ch_ret = np.where(ok_prev, np.log(ca) - np.log(prev_ca), np.nan)
        ch_level = np.where(np.isfinite(ca) & (ca > 0.0), np.log(ca), np.nan)
        ch_rng = np.where(np.isfinite(ha) & np.isfinite(la) & np.isfinite(ca)
                          & (ca > 0.0) & ((ha - la) >= 0.0), (ha - la) / ca, np.nan)
        ch_min = np.asarray(d["minute"], dtype=np.float64) / 1000.0
        ch_vol = np.where(np.isfinite(v) & (v > -1.0), np.log1p(v), np.nan)
        vb = (np.isfinite(ch_ret) & np.isfinite(ch_level) & np.isfinite(ch_rng)
              & np.isfinite(ch_min) & np.isfinite(ch_vol))
        ch_ret = np.where(np.isfinite(ch_ret), ch_ret, 0.0)
        ch_level = np.where(np.isfinite(ch_level), ch_level, 0.0)
        ch_rng = np.where(np.isfinite(ch_rng), ch_rng, 0.0)
        ch_vol = np.where(np.isfinite(ch_vol), ch_vol, 0.0)
        # --- index баров по (day, hour) ---------------------------------------
        key_of: dict[tuple, list[int]] = {}
        for j in range(len(d)):
            key_of.setdefault((day_np[j], int(hour_np[j])), []).append(j)
        # --- заполнение строк df этого имени ----------------------------------
        r0, r1 = lo_of[i], hi_of[i]
        miss = 0
        for jj in range(r0, r1):
            kday = sl_day[jj]
            khour = int(sl_hour[jj])
            idxs = key_of.get((kday, khour))
            if idxs is None:
                miss += 1
                continue
            k = np.asarray(idxs, dtype=np.int64)
            if len(k) > T:
                k = k[len(k) - T:]              # максимум T последних бар (часа)
            # C1-контракт окна: только бары часа/дня слота (hour==slot_hour,
            # day==slot_day; нет hour>slot_hour/следующего дня) — выборка по
            # точному ключу (day,hour), фиксируем явным assert'ом (п.1 ревью).
            assert (day_np[k] == kday).all(), "бар не дня слота"
            assert (hour_np[k] == khour).all(), "bar hour != час слота / next day"
            pos = T - len(k)
            s = int(slot_arr[jj])
            cn = int(col_arr[jj])
            blk = np.zeros((len(k), C), dtype=np.float64)
            blk[:, 0] = ch_ret[k]
            blk[:, 1] = ch_level[k]
            blk[:, 2] = ch_rng[k]
            blk[:, 3] = ch_min[k]
            blk[:, 4] = ch_vol[k]
            blk[:, 5] = vb[k].astype(np.float64)
            X[s, cn, pos:T, :] = blk.astype(np.float16)
            n_valid_ok += int(vb[k].sum())
            n_written += 1
        print(f"[d2 {i+1}/{len(names)}] {name}: bars={len(d)} rows={r1-r0} "
              f"written={n_written} n_valid={n_valid_ok} miss={miss} "
              f"t={time.time()-t0:.0f}s", flush=True)

    assert n_valid_ok > 0, "Xseq: ни одной валидной ячейки"
    X.flush()
    shape_t = tuple(int(x) for x in shape)
    qa = _qa_smoke(X, n_valid_ok) if limit is not None else {}
    ws = scan_window_attributes(X) if limit is None else {}
    meta = {
        "channels": list(CHANNELS), "T": int(T), "C": int(C), "dtype": "float16",
        "shape": list(shape_t), "n_slots": int(n_slots), "n_names": int(n_names),
        "n_written_cells": int(n_written),
        "n_valid_cells": int(n_valid_ok),
        "VAL_END": VAL_END_MSK, "limit": limit,
        "partial": limit is not None,
        "size_bytes": int(Path(out_path).stat().st_size),
        "sha256": sha256_file(out_path),
        "elapsed_s": round(time.time() - t0, 1),
        "qa_smoke": qa,
        "window_stats": ws,
    }
    mj = CACHE / "meta.json"
    mj.write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[d2-windows] done n_valid={n_valid_ok} sha256={meta['sha256'][:16]}… "
          f"elapsed={meta['elapsed_s']}s", flush=True)
    return meta


# ---------------------------------------------------------------------------
# C. обучение (GPU; код есть, но не запускается этим дравером-субагентом)
# ---------------------------------------------------------------------------

def require_cuda() -> str:
    import torch
    if not torch.cuda.is_available():
        raise SystemExit("require_cuda: CUDA недоступен — CPU-обучение запрещено (RULES §6)")
    return "cuda:0"


def train_d2(args: argparse.Namespace, Xseq, data: dict, meta: dict, target_vals,
             fwd, slot_row, col_arr, n_slots, n_names, slot_year) -> tuple[np.ndarray, dict]:
    """5 сидов (SEED..SEED+n-1) × fold 1..n_folds OOF → ансамбль G_D2 (GPU)."""
    import torch
    device = require_cuda()
    b2fg.set_determinism()
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)   # как n4b
    n4b = _n4b()

    hp = dict(D2_HP)
    if args.smoke:
        hp = dict(hp, batch=8, epochs=2)
    n_seeds = 1 if args.smoke else int(args.seeds)
    n_folds = 1 if args.smoke else int(args.folds)
    seed_list = [SEED] if args.smoke else [SEED + i for i in range(n_seeds)]

    stats_cache: dict = {}                     # per-fold per-name z-статистики (fit), общий
    oofs: list[np.ndarray] = []
    ics: list[np.ndarray] = []
    for i, seed in enumerate(seed_list):
        oof = np.full(data["n_obs"], np.nan, dtype=np.float64)
        fold_meta: dict = {}
        for f in range(1, n_folds + 1):
            oof_f, fm = n4b.run_fold(data, Xseq, f, data["folds"], target_vals,
                                     device, hp, seed, stats_cache)
            m = np.isfinite(oof_f)
            oof[m] = oof_f[m]
            fold_meta[str(f)] = fm
            torch.cuda.empty_cache()
        np.save(CACHE / f"oof_seed{i}.f32.npy", oof.astype(np.float32))
        Gs = g5t.cs_center(b2fg.build_g_matrix_b1(oof, slot_row, col_arr,
                                                  n_slots, n_names))
        np.savez(CACHE / f"g_seed{i}.npz", G=Gs)
        ic, _ok = b2fg.ic_vector(Gs, fwd, WARMUP)
        oofs.append(np.asarray(oof, dtype=np.float64))
        ics.append(ic)
        print(f"[d2-seed {seed}] IC24_seed={np.nanmean(ic[_ok]):.4f} "
              f"n_eval={int(np.isfinite(oof).sum())} "
              f"best_epoch={[fold_meta[str(j)]['best_epoch'] for j in range(1, n_folds + 1)]}",
              flush=True)

    mean_oof = np.mean(oofs, axis=0)
    G_D2 = g5t.cs_center(b2fg.build_g_matrix_b1(mean_oof, slot_row, col_arr,
                                                n_slots, n_names))
    np.savez(CACHE / "g_D2.npz", G=G_D2)
    return G_D2, {"n_seeds": n_seeds, "n_folds": n_folds, "seeds": seed_list,
                  "hp": hp, "stats_cache_folds": sorted(stats_cache),
                  "ic_vectors": [np.asarray(ic, dtype=np.float64) for ic in ics],
                  "ic_means": [float(np.nanmean(ic[np.isfinite(ic)])) for ic in ics],
                  "git_sha": git_rev(), "device": device}


# ---------------------------------------------------------------------------
# D. референс / судья / книга / отчёт — точно как d1 (строки 183-349)
# ---------------------------------------------------------------------------

def finalize_report(out: dict, stem: Path) -> None:
    stem.parent.mkdir(parents=True, exist_ok=True)
    stem.with_suffix(".json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    stem.with_suffix(".md").write_text(render_md(out), encoding="utf-8")


def _ic_masked(G: np.ndarray, fwd: np.ndarray, msel: np.ndarray, warn: int,
               min_names: int) -> tuple[np.ndarray, np.ndarray]:
    """(ic[s], mask) как b2fg.ic_vector, но по подмножеству имён msel (n_slots, n_names).
    Для слота ≥ warn и ≥ min_names конечных имён в msel — spearman G vs fwd."""
    n = int(G.shape[0])
    ic = np.full(n, np.nan, dtype=np.float64)
    for s in range(warn, n):
        fin = np.isfinite(G[s, :]) & np.isfinite(fwd[s, :]) & msel[s, :]
        if int(fin.sum()) < min_names:
            continue
        ic[s] = _scs.spearmanr(G[s, fin], fwd[s, fin]).statistic
    return ic, np.isfinite(ic)


def _ic_by_window_bars(G_base, G_G1, G_D2, fwd, nbar: np.ndarray) -> dict | None:
    """I2: разбиение ΔIC24 (D2 vs G1, справка base) по плотности 1m-окна
    (число минутных баров часа слота). Паритет MIN_ROWS=20 у G1: bucket lt20 —
    окна <20 баров (у G1 фича-строка NaN), ge20 — ≥20 (как-есть сравнение);
    + более мелкие b20_40/b40_60 для локализации концентрации ΔIC."""
    n_slots, n_names = int(nbar.shape[0]), int(nbar.shape[1])
    assert G_base.shape == G_G1.shape == G_D2.shape == (n_slots, n_names)
    assert nbar.dtype == np.uint8 and int(nbar.max()) <= T
    buckets = {
        "lt20_1_19": (nbar > 0) & (nbar < 20),
        "ge20_20_60": nbar >= 20,
        "b20_40": (nbar >= 20) & (nbar < 40),
        "b40_60": (nbar >= 40) & (nbar <= T),
    }
    out: dict = {}
    total_kept = 0
    for name, msel in buckets.items():
        cb, ob = _ic_masked(G_base, fwd, msel, WARMUP, MIN_SPEARMAN_NAMES)
        cg, og = _ic_masked(G_G1, fwd, msel, WARMUP, MIN_SPEARMAN_NAMES)
        cd, od = _ic_masked(G_D2, fwd, msel, WARMUP, MIN_SPEARMAN_NAMES)
        nr = int(msel.sum())
        out[name] = {
            "n_cells": nr,
            "n_slots": int(ob.sum()),
            "ic_base": round(float(np.nanmean(cb[ob])), 4) if ob.any() else None,
            "ic_g1": round(float(np.nanmean(cg[og])), 4) if og.any() else None,
            "ic_d2": round(float(np.nanmean(cd[od])), 4) if od.any() else None,
            "d_d2_g1": round(float(np.nanmean(cd[od]) - np.nanmean(cg[og])), 4)
                       if od.any() and og.any() else None,
            "d_d2_base": round(float(np.nanmean(cd[od]) - np.nanmean(cb[ob])), 4)
                         if od.any() and ob.any() else None,
        }
        total_kept += nr
    out["_note"] = ("пер-бакетный пер-слотовый spearman (min_names=2); G1 MIN_ROWS=20 "
                    "→ окна lt20 у G1 в регрессии NaN-фича; 'n_slots' — слоты с ≥2 "
                    "конечными именами в баке; WARMUP=60")
    out["keep_false_cells"] = int(n_slots * n_names
                                  - np.count_nonzero(nbar > 0))
    return out


def judge_and_report(G_D2, refs: dict, *, seeds_cfg: dict, mock: bool, stem: Path) -> dict:
    """G_D2/G_base/G_G1/fwd/slot_year → sanity + парный гейт + книга + отчёт."""
    G_base = refs["G_base"]
    G_G1 = refs["G_G1"]
    fwd = refs["fwd"]
    slot_year = refs["slot_year"]
    n_slots, n_names = G_D2.shape
    assert G_base.shape == G_G1.shape == G_D2.shape == (n_slots, n_names)

    ic_base, _ob = b2fg.ic_vector(G_base, fwd, WARMUP)
    ic_g1, _o1 = b2fg.ic_vector(G_G1, fwd, WARMUP)
    ic_d2, _od = b2fg.ic_vector(G_D2, fwd, WARMUP)
    san = {"ic_base_all": round(float(np.nanmean(ic_base[_ob])), 4),
           "ic_g1_all": round(float(np.nanmean(ic_g1[_o1])), 4),
           "ic_d2_all": round(float(np.nanmean(ic_d2[_od])), 4)}
    print(f"[d2-sanity] B2-референс IC24: base={san['ic_base_all']} (ожид .0246) "
          f"G1={san['ic_g1_all']} (ожид .0362) · D2={san['ic_d2_all']}", flush=True)

    # --- парная ΔIC24: D2 vs G1 (формула T-20270101-D1/B2) ---------------------
    paired = b2fg.paired_by_year(ic_g1, ic_d2, slot_year)
    n_pos_years = int(sum(1 for y, r in paired["by_year"].items()
                          if r.get("d_mean") is not None and r["d_mean"] > 0))
    n_years = int(len(paired["by_year"]))
    gate = bool(paired["all"].get("pass_gate", False) and n_pos_years >= 5)

    # --- ΔEV-книга судьи v6: D2 vs G1 (справка; k4/H24, патч VAL_END) -----------
    from nn_robot.signal.surge_judge_v6 import judge_hh_v6 as judge  # noqa: E402
    p_ctx = b2book.build_p_ctx()
    st_g1, res_g1, _ = b2book.book(p_ctx, judge, G_G1, k=4, H=H, guards=True, dec=0.65)
    st_d2, res_d2, _ = b2book.book(p_ctx, judge, G_D2, k=4, H=H, guards=True, dec=0.65)
    assert st_g1["n_test"] == 0 and st_d2["n_test"] == 0, "n_test != 0"
    by_g1 = b2book.by_year(res_g1, p_ctx["sh_adj"])
    by_d2 = b2book.by_year(res_d2, p_ctx["sh_adj"])
    book_rows = {
        "G1(reg)": {"ic24": san["ic_g1_all"],
                    "mean_pct": st_g1["mean_pct"], "r_w_bp": st_g1["r_w_bp"],
                    "n": int(st_g1["n"]), "T": st_g1["turnover_T_Nav_per_month"],
                    "cost": st_g1["cost"], "maxDD": st_g1["maxDD"],
                    "p5": st_g1["p5"], "worst": st_g1["worst"]},
        "D2(1mNN)": {"ic24": san["ic_d2_all"],
                     "mean_pct": st_d2["mean_pct"], "r_w_bp": st_d2["r_w_bp"],
                     "n": int(st_d2["n"]), "T": st_d2["turnover_T_Nav_per_month"],
                     "cost": st_d2["cost"], "maxDD": st_d2["maxDD"],
                     "p5": st_d2["p5"], "worst": st_d2["worst"]},
    }
    de = {"d_mean_pct": round(float(st_d2["mean_pct"] - st_g1["mean_pct"]), 4),
          "d_rw": round(float(st_d2["r_w_bp"] - st_g1["r_w_bp"]), 2),
          "d_n": int(st_d2["n"] - st_g1["n"]),
          "direction": ("improves" if st_d2["mean_pct"] > st_g1["mean_pct"]
                        else "worsens")}
    print(f"[d2-book] G1: {st_g1['mean_pct']} %/мес · r_w {st_g1['r_w_bp']} бп · "
          f"n {st_g1['n']} · T {st_g1['turnover_T_Nav_per_month']} (ожид .643/30.83)",
          flush=True)
    print(f"[d2-book] D2: {st_d2['mean_pct']} %/мес · r_w {st_d2['r_w_bp']} бп · "
          f"n {st_d2['n']} · T {st_d2['turnover_T_Nav_per_month']} · "
          f"Δ mean {de['d_mean_pct']:+.3f} · Δ r_w {de['d_rw']:+.2f} · {de['direction']}",
          flush=True)

    # --- I2: разбиение ΔIC по плотности 1m-окна (интерпретация, не ворота) -----
    ic_by_bars = None
    nbars_path = CACHE / "nbars.u8.npy"
    if nbars_path.exists():
        nbar = np.load(nbars_path)
        assert nbar.shape == (n_slots, n_names)
        ic_by_bars = _ic_by_window_bars(G_base, G_G1, G_D2, fwd, nbar)
        print(f"[d2-icb] I2 buckets: "
              f"lt20={ic_by_bars.get('lt20_1_19', {})} "
              f"ge20={ic_by_bars.get('ge20_20_60', {})}", flush=True)

    out = {
        "ticket": TICKET, "step": "D2", "n_test_read": 0, "mock": bool(mock),
        "panel": {"n_slots": n_slots, "n_names": n_names,
                  "val_end": str(b1.VAL_END_B1.date())},
        "model": {"kind": "set_transformer_1m", "n_channels": C, "T": T,
                  "arch": ARCH, "loss": LOSS, "frozen_n4b_note": FROZEN_N4B,
                  "hp": seeds_cfg.get("hp", D2_HP),
                  "n_seeds": seeds_cfg.get("n_seeds", "--mock--"),
                  "n_folds": seeds_cfg.get("n_folds", "--mock--"),
                  "seeds": seeds_cfg.get("seeds", []),
                  "ic_seeds": seeds_cfg.get("ic_means", [])},
        "windows": seeds_cfg.get("window_stats"),
        "ic_by_window_bars": ic_by_bars,
        "sanity": san,
        "paired_dIC24_D2_vs_G1": paired,
        "gate": {"verdict": bool(gate), "required": "t>1.65 & ci_lo>0 & >=5/7 yr",
                 "t": paired["all"].get("t"),
                 "ci_lo_1s": paired["all"].get("ci", {}).get("lo"),
                 "n_pos_years": n_pos_years, "n_years": n_years,
                 "seed_dispersion": _seed_dispersion(ic_g1, slot_year, seeds_cfg),
                 "seeds": _seed_stats(ic_g1, slot_year, seeds_cfg)},
        "book": {"policy": dict(b2book.CFG, cost_bp_side=b2book.COST_BP_SIDE,
                                risk_cap_nav=True, cash_break=True, rank_gate=True,
                                signed=True, liq=True),
                 "VAL_END_patch": "surge_judge_v6.VAL_END -> 2025-12-02 (n_test=0 audit)",
                 "rows": book_rows, "de": de,
                 "by_year": {"G1": {str(y): by_g1[str(y)] for y in range(2019, 2026)
                                    if str(y) in by_g1},
                             "D2": {str(y): by_d2[str(y)] for y in range(2019, 2026)
                                    if str(y) in by_d2}}},
        "runtime": {"git_sha": seeds_cfg.get("git_sha", git_rev()),
                    "seed": SEED, "gpu_name": seeds_cfg.get("gpu_name", "?"),
                    "total_elapsed_s": seeds_cfg.get("total_elapsed_s", 0)},
    }
    finalize_report(out, stem)
    print(json.dumps({"report": str(stem) + ".json", "mock": bool(mock),
                      "n_test_read": 0, "gate": gate, "de": de, "sanity": san},
                     ensure_ascii=False, indent=1))
    return out


def _seed_dispersion(ic_g1, slot_year, seeds_cfg) -> dict:
    """Разброс ΔIC по сидам (медиана/мин/макс) — парная по слотам vs G1."""
    vecs = seeds_cfg.get("ic_vectors")
    if not vecs:
        return {"median_d": None, "min_d": None, "max_d": None, "n": 0, "mock": True}
    ds = []
    for ic_i in vecs:
        pa_i = b2fg.paired_by_year(ic_g1, ic_i, slot_year)
        d = pa_i["all"].get("d_mean")
        if d is not None:
            ds.append(float(d))
    if not ds:
        return {"n": 0}
    return {"median_d": round(float(np.median(ds)), 4),
            "min_d": round(float(np.min(ds)), 4),
            "max_d": round(float(np.max(ds)), 4), "n": len(ds)}


def _seed_stats(ic_g1, slot_year, seeds_cfg) -> list[dict]:
    """Per-seed парная ΔIC vs G1 (для отчёта); пусто при mock."""
    vecs = seeds_cfg.get("ic_vectors")
    if not vecs:
        return []
    out = []
    seeds = seeds_cfg.get("seeds", [])
    for idx, ic_i in enumerate(vecs):
        pa_i = b2fg.paired_by_year(ic_g1, ic_i, slot_year)
        seed = int(seeds[idx]) if idx < len(seeds) else SEED + idx
        out.append({"seed": seed, "ic24": pa_i["all"].get("ic_arm"),
                    "d_ic": pa_i["all"].get("d_mean"),
                    "t": pa_i["all"].get("t"),
                    "gate": pa_i["all"].get("pass_gate")})
    return out


def render_md(out: dict) -> str:
    pair = out["paired_dIC24_D2_vs_G1"]["all"]
    ci = pair.get("ci", {})
    p_years = out["gate"]["n_pos_years"]
    by = out["paired_dIC24_D2_vs_G1"]["by_year"]
    yr = " ".join(f"{y}:{r['d_mean']}" for y, r in sorted(by.items()))
    bk = out["book"]
    rows = bk["rows"]
    de = bk["de"]
    mock_tag = "· **MOCK (G_D2 := G_G1)**" if out.get("mock") else ""
    m = out["model"]
    L = [
        f"# D2 — кастомная 1m-модель (set-attention) (PLAN-20270101, {out['ticket']}, "
        f"n_test=0){mock_tag}",
        "",
        f"- Панель **B1**: {out['panel']['n_slots']} слотов × {out['panel']['n_names']} имён, "
        f"≤ {out['panel']['val_end']} (adjusted, G3-маска, soft-247).",
        f"- Модель: {m['kind']} · C={m['n_channels']} · T={m['T']} · "
        f"{m['n_seeds']} сидов (ансамбль OOF) · fold 1..{m.get('n_folds', 7)} OOF "
        f"(purge/embargo 8/24, ADR-0090).",
        f"- Архитектура: {m['arch']}",
        f"- Loss: {m['loss']} · HP frozen: {json.dumps(m['hp'], ensure_ascii=False)} "
        f"({m['frozen_n4b_note']}).",
        "",
        "### Окна 1m (I1/Q3, п.4 дизайн-ревью)",
    ]
    ws = out.get("windows")
    if ws:
        L.append(f"- keep=False имён/слот (пустых окон, скор конечен): среднее "
                 f"**{ws['keep_false_names_per_slot_avg']}** · окон с баров <20 "
                 f"**{ws['win_lt20_share']}** против ≥20 **{ws['win_ge20_share']}** "
                 f"(паритет G1 MIN_ROWS=20) · n_valid_cells={ws['n_valid_cells']}.")
    else:
        L.append("- (не в mock / окна не собраны — метрика недоступна)")
    L.append("- Скоры keep=False имён конечны: n4b head выдаёт скор через constant prior "
             "от market-токена (в наборе), NaN не вводится — симметрия руке G1 (GBDT "
             "на NaN-фичах даёт конечный скор). В валидных ячейках каналов 0..4 NaN "
             "отсутствует (0 вместо NaN, assert после сборки).")
    icb = out.get("ic_by_window_bars")
    if icb:
        L += [
            "",
            "### Разбиение ΔIC по плотности 1m-окна (I2; сколько баров часа у ячейки)",
            "| bucket (баров в окне) | ячеек | слотов | IC base | IC G1 | IC D2 | ΔIC D2−G1 | ΔIC D2−base |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for k in ("lt20_1_19", "ge20_20_60", "b20_40", "b40_60"):
            b = icb.get(k)
            if not b:
                continue
            L.append(f"| {k} | {b['n_cells']} | {b['n_slots']} | {b['ic_base']} | "
                     f"{b['ic_g1']} | {b['ic_d2']} | {b['d_d2_g1']} | {b['d_d2_base']} |")
        L.append(f"- keep=False ячеек (0 баров, только prior D2): {icb['keep_false_cells']}. "
                 f"- {icb['_note']}.")
    else:
        L.append("- (ic_by_window_bars недоступен: нет матрицы nbars — mock/не собрано)")
    L += [
        "",
        "### Самопроверка базы (B2-референс IC24)",
        f"baseline {out['sanity']['ic_base_all']} (ожид .0246) · G1 {out['sanity']['ic_g1_all']} "
        f"(ожид .0362) · D2 {out['sanity']['ic_d2_all']}.",
        "",
        "### Ворота 1 — парная ΔIC24: D2 vs G1 (гейт: t>1.65 & одностор. 95% lo>0 & ≥5/7 лет)",
        f"ΔIC24 ALL **{pair.get('d_mean')}** (IC {pair.get('ic_base')}→{pair.get('ic_arm')}) · "
        f"t **{pair.get('t')}** · одностор. lo={ci.get('lo')} · "
        f"позитивных лет **{p_years}/{out['gate']['n_years']}** · "
        f"boot-years CI {pair.get('boot_years', {}).get('ci')} · "
        f"**гейт: {'PASS' if out['gate']['verdict'] else 'FAIL'}**",
    ]
    if out["gate"]["seeds"]:
        sd = out["gate"]["seed_dispersion"]
        L.append(f"- Разброс по сидам: ΔIC медиана {sd['median_d']} "
                 f"(мин {sd['min_d']} / макс {sd['max_d']}).")
    L += [
        f"- по-годовая ΔIC: {yr}",
        "",
        "### Ворота 2 — ΔEV-книга судьи v6 (справка; k4/H24, frozen HP)",
        "| рука | IC24 | mean %/мес | r_w бп | n | T | cost %/мес | maxDD | p5 | worst |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for tag in ("G1(reg)", "D2(1mNN)"):
        r = rows[tag]
        L.append(f"| {tag} | {r['ic24']} | {r['mean_pct']} | {r['r_w_bp']} | {r['n']} | "
                 f"{r['T']} | {r['cost']} | {r['maxDD']} | {r['p5']} | {r['worst']} |")
    L += [
        "",
        f"- Δ mean **{de['d_mean_pct']:+.3f} %/мес** · Δ r_w **{de['d_rw']:+.2f} бп** · "
        f"Δ n {de['d_n']:+d} · книга **{de['direction']}** · n_test=0 обе руки.",
        "",
        "## Вердикт D2 (диагностика)",
        "- Пре-рег T-20270101-D2: D2-скор с ΔIC24 CI>0 и/или улучшение книги относительно "
        "G1 — база для C1 (таргет = сделка) / E1 (политика+сайзинг); если D2 ≤ G1 по "
        "обоим метрам — 1m-путь исчерпан и на кастомной архитектуре, маршрут → C1 или "
        "каденция 30m/15m (широта, R1) — тоже число, не стоп.",
        f"- `test` не читался (n_test=0); ворота/риск-лимиты/сплит не менялись.",
        "",
        "## Runtime",
        f"- git sha `{out['runtime']['git_sha']}` · seed {out['runtime']['seed']} · "
        f"GPU {out['runtime']['gpu_name']} · elapsed {out['runtime']['total_elapsed_s']}s",
        "- Политика книги: " + json.dumps(bk["policy"], ensure_ascii=False),
        f"- патч VAL_END: {bk['VAL_END_patch']}",
    ]
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--only-data", action="store_true",
                    help="построить/закэшировать Xseq (windows) без GPU")
    ap.add_argument("--limit", type=int, default=None,
                    help="число имён для окон (только smoke/only-data)")
    ap.add_argument("--seeds", type=int, default=5, help="число сидов (20270101..)")
    ap.add_argument("--folds", type=int, default=7, help="число фолдов OOF (1..7)")
    ap.add_argument("--smoke", action="store_true",
                    help="1 сид/1 фолд/2 эпохи/batch 8 (вызовет GPU — НЕ запускать самим)")
    ap.add_argument("--mock-g1", action="store_true",
                    help="debug: G_D2 := G_G1, отчёт в .tmp/d2-20270101/mock-report.*")
    a = ap.parse_args(argv)
    CACHE.mkdir(parents=True, exist_ok=True)

    if a.limit is not None and not a.only_data:
        raise SystemExit("--limit только для --only-data (смоук/препроцессор)")

    t0 = time.time()
    # ---------------- данные (CPU, реюз B2/B1) ------------------------------
    pr = b2fg.ensure_panel()
    panel = pr["panel_adj"]
    n_slots, n_names = int(panel.n), int(panel.m)
    df, slot_arr, col_arr, data_folds = b2fg.build_cv(panel)
    n_obs = int(len(df))
    slot_row = df["slot_row"].to_numpy(dtype=np.int64)
    name_col = df["name_col"].to_numpy(dtype=np.int64)
    print(f"[d2-data] n_obs={n_obs} n_slots={n_slots} n_names={n_names}", flush=True)
    assert pd.Timestamp(df["day"].max()) <= b1.VAL_END_B1, "index после val_end (test!)"
    assert pd.Timestamp(max(panel.slot_day)) <= b1.VAL_END_B1
    slot_year = np.array([int(pd.Timestamp(d).year) for d in panel.slot_day],
                         dtype=np.int64)

    # fwd24 (IC-базис, gross; идентичен d1 — пересчёт и сохранение в d2-кэше)
    close_mat = np.asarray(panel.close, dtype=np.float64)
    fwd = d0s.forward_own_returns(close_mat, H)
    np.save(CACHE / "fwd24.f32.npy", fwd.astype(np.float32))

    # ---------------- Xseq windows (CPU) -------------------------------------
    XDAT = CACHE / "X.dat"
    META = CACHE / "meta.json"
    if a.mock_g1:
        meta = None                       # mock не строит окна (GPU не нужен)
    else:
        x_exists, partial = XDAT.exists(), False
        if x_exists and META.exists():
            partial = bool(json.loads(META.read_text(encoding="utf-8")).get("limit"))
        else:
            partial = bool(x_exists)      # X.dat без meta.json (обрыв билда) → пересобрать
        if a.limit is not None:
            meta = build_windows(pr, df, slot_arr, col_arr, XDAT, limit=a.limit)
        elif a.only_data or not x_exists or partial:
            meta = build_windows(pr, df, slot_arr, col_arr, XDAT, limit=None)
        else:
            meta = json.loads(META.read_text(encoding="utf-8"))
            assert list(meta["shape"]) == [n_slots, n_names, T, C], "meta shape mismatch"
            assert meta.get("VAL_END") == VAL_END_MSK, "meta VAL_END != текущий (B1 пересобран?)"
            assert int(meta.get("n_slots", -1)) == n_slots and \
                int(meta.get("n_names", -1)) == n_names, "meta сетка != панели"
            print(f"[d2-windows] reuse кэш X.dat (sha256 {meta['sha256'][:16]}…)",
                  flush=True)

    if a.only_data:
        print(json.dumps({"mode": "only-data", "Xseq": str(XDAT),
                          "meta": str(CACHE / "meta.json"),
                          "fwd24": str(CACHE / "fwd24.f32.npy"),
                          "n_test_read": 0, "elapsed_s": round(time.time() - t0, 1)},
                         ensure_ascii=False))
        return 0

    # ---------------- референс (B2-кэши) -------------------------------------
    refs = {
        "G_base": np.asarray(np.load(B2_CACHE / "g_baseline.npz")["G"], dtype=np.float64),
        "G_G1": np.asarray(np.load(B2_CACHE / "g_G1.npz")["G"], dtype=np.float64),
        "fwd": fwd, "slot_year": slot_year,
    }
    assert refs["G_base"].shape == refs["G_G1"].shape == (n_slots, n_names)

    if a.mock_g1:
        # debug plumbing: G_D2 := G_G1 → sanity/парный/книга/отчёт без обучения
        mock_cfg = {"n_seeds": "--mock--", "ic_vectors": [], "seeds": [],
                    "window_stats": None,
                    "total_elapsed_s": round(time.time() - t0, 1)}
        judge_and_report(np.asarray(refs["G_G1"], dtype=np.float64).copy(),
                         refs, seeds_cfg=mock_cfg, mock=True,
                         stem=CACHE / "mock-report")
        return 0

    Xseq = np.memmap(XDAT, dtype=np.float16, mode="r",
                     shape=(n_slots, n_names, T, C))

    # I2: матрица числа баров 1m-окна на ячейку (кэш; если нет — один CPU-проход)
    nbars_path = CACHE / "nbars.u8.npy"
    if not nbars_path.exists():
        Nm = np.zeros((n_slots, n_names), dtype=np.uint8)
        for s in range(n_slots):
            w = np.asarray(Xseq[s], dtype=np.float16)
            Nm[s, :] = (w[:, :, VALID_CH] > 0.5).sum(axis=1)
        np.save(nbars_path, Nm)
        print(f"[d2-nbars] computed+saved {nbars_path.name} "
              f"n_nonzero={int((Nm > 0).sum())}", flush=True)
    else:
        print(f"[d2-nbars] reuse {nbars_path.name}", flush=True)

    # ---------------- y: per-slot rank_pct_h24 (net) — аддитив D1 -------------
    y_path = D1_CACHE / "y_rank.f32.npy"
    assert y_path.exists(), f"нет y_rank из D1: {y_path} — сначала прогон d1"
    Y_rank = np.load(y_path)
    assert Y_rank.ndim == 2 and Y_rank.shape[1] == 1 and Y_rank.shape[0] == n_obs, \
        f"y_rank shape {Y_rank.shape} != ({n_obs}, 1)"
    target_vals = Y_rank[:, 0].astype(np.float64)

    # ---------------- GPU-обучение (не запускается этим субагентом) -----------
    gpu0 = g5t.nvidia_smi() if hasattr(g5t, "nvidia_smi") else {}
    data = {"n_obs": n_obs, "slot_row": slot_row, "name_col": name_col,
            "folds": data_folds, "Xseq_meta": meta}
    print(f"[d2-train] hp={D2_HP} n_seeds={a.seeds} folds={a.folds} "
          f"gpu={gpu0.get('name', '?')}", flush=True)
    G_D2, train_cfg = train_d2(a, Xseq, data, meta, target_vals, fwd,
                               slot_row, col_arr, n_slots, n_names, slot_year)
    train_cfg.update({"total_elapsed_s": round(time.time() - t0, 1),
                      "gpu_name": gpu0.get("name", "?"),
                      "window_stats": meta.get("window_stats")})
    judge_and_report(G_D2, refs, seeds_cfg=train_cfg, mock=False, stem=REPORT_STEM)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
