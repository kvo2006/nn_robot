"""H2 — тесты харнесса B1/N1/softTopK (PLAN-20261220t, T-20261220-69, волна <=12).

Покрывают: purged-фолды (нет пересечения train/eval, purge/embargo),
query-группы rank'а и градации, формы голов N1, pairwise rank-потеря,
OOF→S-матрица, judge-wiring (книга судьи по синтетике), placebo-механизм
(сохранение NaN-паттерна, детерминизм, p-value), FDR (BH), детерминизм B1/N1
(tiny fit, CPU — короткие тесты), резолв таргетов df-d2/df-h1.

CPU-only, без сети и полного датасета; ``test`` >= 2025-04-24 не читается.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from nn_robot.data import hg_d3_cv as cvm
from nn_robot.models import hh_b1_gbdr_rank as B
from nn_robot.models import hh_n1_multitask as N
from nn_robot.signal.hg_hourly_judge import build_hourly_panels


# --------------------------------------------------------------------------- #
# синтетика (канонический порядок строк: name-major (name_col, day, hour))
# --------------------------------------------------------------------------- #
HOURS = (10, 11, 12, 13)


def _idx(n_days=10, n_names=2):
    rows = []
    for nm in range(n_names):
        for d in range(n_days):
            day = pd.Timestamp("2024-01-01") + pd.Timedelta(days=d)
            for hi, hh in enumerate(HOURS):
                rows.append((f"S{nm}", day, hh, d * len(HOURS) + hi, nm, "train"))
    return pd.DataFrame(rows, columns=["secid", "day", "hour", "slot_row",
                                       "name_col", "split"])


# --------------------------------------------------------------------------- #
# 1. фолды: нет пересечения train/eval, хронология, кол-ва
# --------------------------------------------------------------------------- #
def test_folds_no_overlap_chronological_and_counts():
    folds = cvm.cv_folds(_idx(), n_folds=2, purge_own=2, embargo_own=1)
    assert len(folds) == 2
    for f in folds:
        assert not (f["train_mask"] & f["eval_mask"]).any()
    # fold0 (warm-up): блок дни 0..4, embargo 1 own-bar/имя -> eval 2×(20−1)=38,
    # train пуст (нет дней до границы)
    assert int(folds[0]["train_mask"].sum()) == 0
    assert int(folds[0]["eval_mask"].sum()) == 38
    # fold1: train = дни<5 минус purge 2 own-бара/имя -> 2×18=36; eval блок 5..9
    assert int(folds[1]["train_mask"].sum()) == 36
    assert int(folds[1]["eval_mask"].sum()) == 38
    # eval-блоки не пересекаются
    assert not (folds[0]["eval_mask"] & folds[1]["eval_mask"]).any()
    # хронология: все дни eval fold0 строго до всех дней eval fold1
    idx = _idx()
    d0 = idx.loc[folds[0]["eval_mask"], "day"]
    d1 = idx.loc[folds[1]["eval_mask"], "day"]
    assert (d0.max() < d1.min())


# --------------------------------------------------------------------------- #
# 2. purge/embargo по собственным барам
# --------------------------------------------------------------------------- #
def test_folds_purge_and_embargo_own_bars():
    idx = _idx()
    folds = cvm.cv_folds(idx, n_folds=2, purge_own=2, embargo_own=1)
    split = idx["split"].astype(str).to_numpy()
    dr = cvm.cv_folds.__globals__["_day_rank"](idx)
    pos = cvm.own_positions(idx)
    name = idx["name_col"].to_numpy()
    trm = folds[1]["train_mask"]
    evm = folds[1]["eval_mask"]
    # purge: строка в train (dr<5) с last-2 own-барами перед границей исключена
    before = dr < 5
    for j in (0, 1):
        sel = before & (name == j)
        tot = int(sel.sum())
        owned = pos[sel]
        tail = np.flatnonzero(owned >= tot - 2)          # последние 2 own-бара
        assert np.all(trm[sel][tail] == False)           # purged из train
        assert np.all(trm[sel][np.flatnonzero(owned < tot - 2)] == True)
    # embargo: eval-строка блока с первым own-баром исключена
    block = (dr >= 5) & (dr < 10)
    for j in (0, 1):
        sel = block & (name == j)
        owned = pos[sel]
        first = np.flatnonzero(owned == owned.min())
        assert np.all(evm[sel][first] == False)
        assert np.all(evm[sel][np.flatnonzero(owned > owned.min())] == True)


# --------------------------------------------------------------------------- #
# 3. rank-группы (query = слот, >= 2 finit rows) и градации
# --------------------------------------------------------------------------- #
def test_rank_groups_ge2_rows_and_grades():
    slot = np.array([0, 0, 0, 1, 1, 2, 3, 3, 3, 3], dtype=np.int64)
    y = np.array([0.9, 0.2, 0.5, 0.4, np.nan, 0.1, 0.8, 0.6, 0.7, 0.5])
    ids, gs = B.build_rank_groups(slot, np.isfinite(y), min_rows=2)
    # слоты 0 (3 finit), 3 (4 finit) — входят; слот 1 (1 finit) и 2 (1 finit) — нет
    assert sorted(gs.tolist()) == [3, 4]
    assert int(gs.sum()) == len(ids)
    slots_kept = slot[ids]
    assert set(slots_kept) == {0, 3}
    # порядок: внутри слота строки сосредоточены (ids отсортированы по slot)
    assert np.all(np.diff(slot[ids]) >= 0)
    # градации
    g = B.rank_to_grades(np.array([0.0, 0.499, 1.0, np.nan]))
    assert np.array_equal(g[:3], np.array([0.0, 15.0, 31.0]))
    assert np.isnan(g[3])
    # монотонность на непрерывном отрезке
    xx = np.linspace(0.0, 1.0, 100)
    gx = B.rank_to_grades(xx)
    assert np.all(np.diff(gx) >= 0)


# --------------------------------------------------------------------------- #
# 4. формы голов N1
# --------------------------------------------------------------------------- #
def test_n1_head_shapes():
    net = N.MLPMultitask(n_feat=8)
    x = np.random.default_rng(0).normal(size=(5, 8))
    xt = _pt_tensor(x)
    r, b, mg, mt = net(xt)
    assert r.shape == (5,)
    assert b.shape == (5, 3)
    assert mg.shape == (5,)
    assert mt.shape == (5,)
    # опциональные головы
    net2 = N.MLPMultitask(n_feat=8, with_magnitude=False, with_meta=False)
    r2, b2, mg2, mt2 = net2(xt)
    assert mg2 is None and mt2 is None


# --------------------------------------------------------------------------- #
# 5. pairwise rank-потеря: ориентация «выше rank -> выше logit»
# --------------------------------------------------------------------------- #
def test_n1_pairwise_loss_orients_by_rank():
    torch = _pt()
    r = torch.tensor([1.0, -1.0, -1.0, 1.0])          # батч-логit'ы 4 строк
    batch = np.array([100, 101, 102, 103], dtype=np.int64)   # row ids
    pairs = np.array([[0, 1], [3, 2]], dtype=np.int64)       # локальные позиции
    rows = torch.tensor(batch)
    t_rank2 = torch.tensor([np.nan] * 100 + [0.8, 0.2, 0.2, 0.9])
    loss = N._compute_loss(
        r, torch.zeros(4, 3), torch.zeros(4), torch.zeros(4),
        pairs, rows, t_rank2, None, None, None, devices="cpu",
        rank_head="pairwise", k=5,
        weights={"rank": 1.0, "barrier": 0.5, "magnitude": 0.3, "meta": 0.3},
        slot_of=np.arange(4))
    exp = float((_softplus(-2.0) + _softplus(-2.0)) / 2.0)
    assert loss.item() == pytest.approx(exp, rel=1e-3)


def _softplus(x):
    return float(np.log1p(np.exp(x)))


def _pt_tensor(x):
    return _pt().from_numpy(np.asarray(x, dtype=np.float32))


def _pt():
    import torch
    return torch


# --------------------------------------------------------------------------- #
# 6. OOF -> S-матрица
# --------------------------------------------------------------------------- #
def test_oof_to_score_matrix_fill_and_guard():
    oof = np.array([0.5, 0.7, np.nan, 1.0], dtype=float)
    slot = np.array([0, 1, 2, 0], dtype=np.int64)
    name = np.array([3, 5, 0, 5], dtype=np.int64)
    S = B.build_oof_score_matrix(oof, slot, name, n_slots=3, m_names=8)
    assert S.shape == (3, 8)
    assert S[0, 3] == 0.5 and S[1, 5] == 0.7 and S[0, 5] == 1.0
    assert np.isnan(S[2, 0])
    assert int((~np.isnan(S)).sum()) == 3
    with pytest.raises(ValueError):
        B.build_oof_score_matrix(oof, slot, name, n_slots=3, m_names=4)  # name 5 OOB


# --------------------------------------------------------------------------- #
# 7. judge-wiring: книга судьи по синтетике (S -> book_metrics)
# --------------------------------------------------------------------------- #
def test_book_metrics_judge_wiring_synthetic():
    n = 30
    names = ["A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L"]
    rows = []
    for i, secid in enumerate(names):
        for t in range(n):
            d = pd.Timestamp("2024-02-01") + pd.Timedelta(days=t // 5)
            hh = 10 + t % 5
            rows.append((secid, d.date(), hh, 100.0 + t / 10.0,
                         100.5 + t / 10.0, 99.5 + t / 10.0, 100.0 + t / 10.0,
                         1e7, 1.0))
    df = pd.DataFrame(rows, columns=["secid", "day", "hour", "open", "high",
                                     "low", "close", "value", "h_bp"])
    df["day"] = pd.to_datetime(df["day"])
    panel = build_hourly_panels(df)
    ep = {}
    for secid in panel.secids:
        for t in range(n):
            d = pd.Timestamp("2024-02-01") + pd.Timedelta(days=t // 5)
            ep[(secid, d, 10 + t % 5)] = 100.0
    S = np.full((panel.n, panel.m), 0.0)
    S[:, panel.secids.index("A")] = 10.0
    book = B.book_metrics(panel, S, ep, tag="t", signed=False, H=2, wall_cap=4,
                          sl=0.02, k=5, start=0, liq=False)
    assert book["trades_total"] > 0
    assert np.isfinite(book["ev_gross_bp"])
    assert book["n_test_in_aggregates"] == 0
    assert book["audit_lookahead"] is True
    assert book["nw_per_month"] > 0


# --------------------------------------------------------------------------- #
# 8. placebo: NaN-паттерн, детерминизм, перестановка внутри слота
# --------------------------------------------------------------------------- #
def test_placebo_keeps_nan_pattern_deterministic_and_shuffles():
    S0 = np.array([[1.0, np.nan, 2.0, 3.0],
                   [np.nan, np.nan, 4.0, np.nan],
                   [5.0, 6.0, 7.0, 8.0]], dtype=float)
    p1 = B.placebo_scores(S0, n_perms=3, seed=11)
    p2 = B.placebo_scores(S0, n_perms=3, seed=11)
    assert len(p1) == 3
    for Sp in p1:
        assert np.array_equal(np.isnan(Sp), np.isnan(S0))
        for s in range(S0.shape[0]):
            assert np.sum(np.isfinite(Sp[s])) == np.sum(np.isfinite(S0[s]))
    for a, b in zip(p1, p2):
        np.testing.assert_array_equal(a, b)
    # что-то реально перемешалось (маловероятно совпасть на всех слотах)
    assert any(not np.array_equal(a, S0) for a in p1)


# --------------------------------------------------------------------------- #
# 9. placebo p-value + FDR (BH)
# --------------------------------------------------------------------------- #
def test_placebo_pvalue_and_fdr_bh():
    assert B.placebo_pvalue(5.0, np.array([2.0, -3.0, 4.0, -6.0, 10.0])) \
        == pytest.approx(3.0 / 6.0)   # |−6| и |10| >= |5| -> count 2 -> 3/6
    assert B.placebo_pvalue(0.0, np.array([1.0, -1.0, 2.0])) == 1.0
    sig, k = B.fdr_bh([0.001, 0.02, 0.5], alpha=0.2)
    assert k == 2
    assert sig.tolist() == [True, True, False]
    sig2, k2 = B.fdr_bh([0.05, 0.9, 0.7, 0.4], alpha=0.3)
    # sorted 0.05,0.4,0.7,0.9 | thr 0.075,0.15,0.225,0.3 -> только 0.05
    assert k2 == 1 and bool(sig2[0])


# --------------------------------------------------------------------------- #
# 10. детерминизм B1 (LightGBM CPU, tiny)
# --------------------------------------------------------------------------- #
def test_b1_determinism_cpu():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(2000, 8)).astype(np.float32)
    slot = np.repeat(np.arange(8), 250).astype(np.int64)
    rpct = np.clip(rng.random(2000) * 0.6 + 0.2, 0.0, 1.0).astype(np.float64)

    def run():
        p, _ = B.fit_lambdarank_lgb(X, rpct, slot, X[:40], n_estimators=5,
                                    device="cpu", seed=0)
        return p
    a, b = run(), run()
    np.testing.assert_array_equal(a, b)


# --------------------------------------------------------------------------- #
# 11. детерминизм N1 (CPU, tiny, 1 сид/1 эпофа)
# --------------------------------------------------------------------------- #
def test_n1_determinism_cpu():
    rng = np.random.default_rng(1)
    n = 600
    X = rng.normal(size=(n, 8)).astype(np.float32)
    slot = np.repeat(np.arange(6), 100).astype(np.int64)
    y = {
        "rank": np.clip(rng.random(n) * 0.5 + 0.3, 0.0, 1.0),
        "barrier": rng.choice([-1.0, 0.0, 1.0], size=n),
        "magnitude": rng.integers(0, 2, size=n).astype(float),
        "meta": rng.integers(0, 2, size=n).astype(float),
    }

    def run():
        score, meta = N.fit_predict_multitask(
            X, tr=np.arange(n), pr=np.arange(n), y=y, slot_of=slot,
            seeds=(7,), n_epochs=1, device="cpu", rank_head="pairwise")
        return score, meta
    (sa, ma), (sb, mb) = run(), run()
    np.testing.assert_array_equal(sa, sb)
    assert ma == mb


# --------------------------------------------------------------------------- #
# 12. резолв таргетов df-d2 и df-h1
# --------------------------------------------------------------------------- #
def test_resolve_target_spec_df2_and_dfh1():
    df2 = ["ret_net_h1", "ret_net_h4", "ret_net_h8", "ret_net_h24",
           "tp_before_sl_24", "barrier_outcome_24", "meta_ok", "is_top5_h8",
           "rank_pct_h8"]
    sp2 = N.resolve_target_spec(df2)
    assert sp2["rank"] == "rank_pct_h8"
    assert sp2["barrier"] == "barrier_outcome_24"
    assert sp2["magnitude"] is None
    assert sp2["meta"] == "meta_ok"
    dfh1 = ["ret_net_h1", "ret_net_h4", "ret_net_h8", "ret_net_h24",
            "rank_pct_h4", "rank_pct_h8", "rank_pct_h24",
            "barrier_outcome_8", "barrier_outcome_24", "tp_before_sl_8",
            "magnitude_8", "meta_8"]
    sp1 = N.resolve_target_spec(dfh1)
    assert sp1["rank"] == "rank_pct_h8"
    assert sp1["barrier"] == "barrier_outcome_8"
    assert sp1["magnitude"] == "magnitude_8"
    assert sp1["meta"] == "meta_8"
    with pytest.raises(ValueError):
        N.resolve_target_spec(["ret_net_h8"])
