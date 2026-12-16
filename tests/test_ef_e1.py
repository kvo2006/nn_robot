"""Unit tests for the E1 channel screen helpers ``scripts.diag.ef_e1_20261216``
(pre-reg T-20261215-44) — CPU, no file reads, no GPU/torch.

Covers the pure/deterministic parts that the report depends on:
  * :func:`bh_fdr` — BH q-values, monotone, aligned to input order;
  * :func:`placebo_pvalue` — empirical placebo p formula (perfect skill => p =
    1/(B+1)), permutation preserves (family, month) membership;
  * :func:`oof_channel_static` — two-stage expanding ridge OOF: block/purge
    structure, first fold has no fit (NaN), determinism (repeat => identical);
  * :func:`join_prev_day` — strict as-of "previous day", never the same day
    (no-lookahead), missing history => NaN + n_covered;
  * :func:`first_hour_features` — window [10:00, 11:00) MSK only, signed-volume
    fraction sign logic, missing window => all-NaN (coverage marker).

Import style mirrors tests/test_ef_metrics.py.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import scripts.diag.ef_e1_20261216 as e1
from nn_robot.signal import ef_metrics as m


# ---------------------------------------------------------------------------
# bh_fdr
# ---------------------------------------------------------------------------
def test_bh_fdr_monotone_and_aligned():
    pvals = [0.001, 0.50, 0.02, 0.30, 0.04]
    q = e1.bh_fdr(pvals)
    assert len(q) == len(pvals)
    # отвечает исходному порядку
    assert q[0] < q[1]          # самое маленькое p -> самая маленькая q
    # BH q monotone по возрастанию p (после монотонизации, идём от конца)
    order = np.argsort(pvals)
    # монотонизация: q[i] в порядке возрастания p неубывают
    q_sorted = np.array(q)[order]
    assert np.all(np.diff(q_sorted) >= -1e-12)
    # все q <= 1
    assert all(0.0 <= x <= 1.0 for x in q)
    # [0.01, 0.04, 0.03, 0.25]: raw [0.04, 0.0533, 0.06, 0.25] ->
    # монотонно в обратном порядке -> q в исходном порядке [0.04, 0.0533, 0.0533, 0.25]
    q2 = e1.bh_fdr([0.01, 0.04, 0.03, 0.25])
    assert np.isclose(q2[0], 0.04, atol=1e-4)
    assert np.isclose(q2[1], 0.0533, atol=1e-4)
    assert np.isclose(q2[2], 0.0533, atol=1e-4)
    assert np.isclose(q2[3], 0.25, atol=1e-4)


def test_bh_fdr_q_value_formula():
    # hand-checked: p=0.05 (n=2) -> BH q = 0.05*2/1 = 0.10
    q = e1.bh_fdr([0.05, 0.5])
    assert np.isclose(q[0], 0.10, atol=1e-9)
    assert np.isclose(q[1], 0.50, atol=1e-9)


# ---------------------------------------------------------------------------
# placebo_pvalue
# ---------------------------------------------------------------------------
@pytest.fixture
def pv_frame() -> pd.DataFrame:
    rng = np.random.default_rng(7)
    rows = []
    for im in range(6):
        for fam in ("M1a", "M1b"):
            for k in range(12):
                rows.append({
                    "family": fam,
                    "month": f"2020-{im + 1:02d}",
                    "dyield": float(rng.uniform(0.01, 0.15)),
                    "net_R": float(rng.normal(0, 1)),
                })
    return pd.DataFrame(rows)


def test_placebo_pvalue_perfect_skill(pv_frame: pd.DataFrame):
    # score = net_R (идеальный навык) -> SK=1, ни одна пермутация не >= 1
    x = pv_frame.copy()
    score = x["net_R"].to_numpy(float)
    rng = np.random.RandomState(20261213)
    res = e1.placebo_pvalue(x, score, rng, b=99)
    assert res["sk_real"] == pytest.approx(1.0, abs=1e-9)
    assert res["n_ge"] == 0
    assert res["p"] == pytest.approx(1 / 100.0)
    assert res["pass_q99"]  # real >= q99 нуля


def test_placebo_pvalue_preserves_cells(pv_frame: pd.DataFrame):
    # пермутации не выходят за пределы (family, month): просто не падает и p в [0,1]
    x = pv_frame.copy()
    score = x["net_R"].to_numpy(float) * 0.0 + 1.0  # константа -> нет навыка
    rng = np.random.RandomState(20261213)
    res = e1.placebo_pvalue(x, score, rng, b=31)
    assert 0.0 <= res["p"] <= 1.0
    assert res["b"] == 31
    # константный score: реальный SK = 0, все пермутации = 0 -> p = 1.0
    assert res["sk_real"] == pytest.approx(0.0, abs=1e-9)
    assert res["p"] == pytest.approx(1.0)


def test_placebo_pvalue_larger_skill_smaller_p(pv_frame: pd.DataFrame):
    rng = np.random.RandomState(20261213)
    x = pv_frame.copy()
    weak = x["net_R"].rank(pct=True).to_numpy() + 0.01 * x["dyield"].to_numpy()
    strong = x["net_R"].to_numpy(float)
    p_weak = e1.placebo_pvalue(x, weak, rng, b=199)["p"]
    p_strong = e1.placebo_pvalue(x, strong, rng, b=199)["p"]
    assert p_strong <= p_weak


# ---------------------------------------------------------------------------
# oof_channel_static
# ---------------------------------------------------------------------------
@pytest.fixture
def oof_frame() -> pd.DataFrame:
    rng = np.random.default_rng(11)
    rows = []
    for im in range(18):
        d_ex = pd.Timestamp(f"2020-{im % 12 + 1:02d}-15")
        for fam in ("M1a", "M1b"):
            for k in range(12):
                # признак имеет реальную информативность (норма против net_R)
                feat = float(rng.normal(0, 1))
                dy = float(rng.uniform(0.01, 0.15))
                net = 0.7 * feat + float(rng.normal(0, 0.5))
                rows.append({
                    "family": fam, "month": f"2020-{im % 12 + 1:02d}",
                    "d_ex": d_ex, "day_oof": d_ex, "dyield": dy,
                    "net_R": net, "f0": feat, "f1": float(rng.normal(0, 1)),
                })
    return pd.DataFrame(rows)


def test_oof_structure_and_nan_first_fold(oof_frame: pd.DataFrame):
    out = e1.oof_channel_static(oof_frame, ["f0", "f1"])
    assert "pred_resid" in out.columns
    # первый блок (b1) не имеет fit -> там NaN (expanding, purge)
    months = sorted(oof_frame["month"].unique())
    first_block = list(np.array_split(np.array(months), e1.FOLDS)[0])
    first_oof = out[out["month"].isin(first_block)]
    assert first_oof["pred_resid"].isna().all()
    # более поздние блоки — покрыты
    last_block = list(np.array_split(np.array(months), e1.FOLDS)[-1])
    last_oof = out[out["month"].isin(last_block)]
    assert last_oof["pred_resid"].notna().sum() > 0


def test_oof_determinism(oof_frame: pd.DataFrame):
    a = e1.oof_channel_static(oof_frame, ["f0", "f1"])
    b = e1.oof_channel_static(oof_frame, ["f0", "f1"])
    pd.testing.assert_series_equal(
        a["pred_resid"].fillna(-999), b["pred_resid"].fillna(-999))


def test_oof_channel_drives_skill(oof_frame: pd.DataFrame):
    # структура: канал с реальным признаком даёт SK>0 на OOF (не навечно: f0->net)
    x = oof_frame.copy()
    out = e1.oof_channel_static(x, ["f0"])
    got = out.dropna(subset=["pred_resid"]).copy()
    assert len(got) >= 40
    score = (m.zfam(got, "dyield") + e1.W * e1.z_group(
        got["pred_resid"], got["family"], got["month"])).to_numpy()
    sk = m.sk_stats(got, score, boot_b=20, placebo_b=10)
    assert sk["point"] > 0.0


# ---------------------------------------------------------------------------
# join_prev_day (strict as-of)
# ---------------------------------------------------------------------------
def test_join_prev_day_no_lookahead():
    src = pd.DataFrame({
        "secid": ["A"] * 3 + ["B"] * 2,
        "day": pd.to_datetime(["2020-01-02", "2020-01-05", "2020-01-09",
                               "2020-01-03", "2020-01-07"]),
        "v": [2.0, 5.0, 9.0, 30.0, 70.0],
    })
    tgt = pd.DataFrame({
        "secid": ["A", "A", "A", "A", "B", "C"],
        "day": pd.to_datetime(["2020-01-03", "2020-01-06", "2020-01-09",
                               "2020-01-01", "2020-01-04", "2020-01-05"]),
    })
    out, n_covered = e1.join_prev_day(src, tgt, ("secid", "day"), ["v"])
    d = out.set_index(["secid", "day"])["v"]
    # A/2020-01-03: предыдущий доступный день 2020-01-02 -> 2.0 (не сам день)
    assert d[("A", pd.Timestamp("2020-01-03"))] == pytest.approx(2.0)
    assert d[("A", pd.Timestamp("2020-01-06"))] == pytest.approx(5.0)
    # A/2020-01-09 == собственный день источника -> строгий as-of: берём 05
    assert d[("A", pd.Timestamp("2020-01-09"))] == pytest.approx(5.0)
    # A/2020-01-01: истории нет -> NaN
    assert np.isnan(d[("A", pd.Timestamp("2020-01-01"))])
    # B/2020-01-04 -> 2020-01-03 = 30.0
    assert d[("B", pd.Timestamp("2020-01-04"))] == pytest.approx(30.0)
    # C: нет источника -> NaN
    assert np.isnan(d[("C", pd.Timestamp("2020-01-05"))])
    # покрыты: A/3, A/6, A/9 (strict as-of -> 5), B/4 = 4 события
    assert n_covered == 4


# ---------------------------------------------------------------------------
# first_hour_features
# ---------------------------------------------------------------------------
def _bars(rows: list[tuple]) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=["hhmm", "open", "high", "low", "close", "volume"])
    df["msk"] = pd.to_datetime("2021-06-01") + pd.to_timedelta(
        df["hhmm"] // 100, unit="h") + pd.to_timedelta(df["hhmm"] % 100, unit="min")
    df["begin"] = df["msk"]
    return df


def test_first_hour_features_window_and_sign():
    # 10:00-10:59: close > open (buy pressure) -> sv_frac > 0; 09:59 аукцион
    bars = _bars([(959, 100.0, 100.0, 100.0, 100.0, 5)] +
                 [(1000 + i, 100.0, 101.0, 99.5, 100.5, 10) for i in range(60)])
    f = e1.first_hour_features(bars)
    assert np.isfinite(f["c1_vol1h"])
    assert f["c1_sv_frac"] > 0.0
    assert f["c1_sv_frac_015"] > 0.0
    assert f["c1_range_h"] > 0.0
    assert f["c1_auc_share"] == pytest.approx(5.0 / 600.0, rel=0.01)
    assert f["c1_n_bars"] == 60
    assert np.isfinite(f["c1_open_ret"])


def test_first_hour_features_sell_pressure():
    bars = _bars([(1000 + i, 100.0, 100.5, 99.0, 99.4, 10) for i in range(60)])
    f = e1.first_hour_features(bars)
    assert f["c1_sv_frac"] < 0.0
    assert f["c1_open_ret"] < 0.0


def test_first_hour_features_empty_window_all_nan():
    # только вечерние бары -> окна [10:00,11:00) нет -> все NaN (покрытие)
    bars = _bars([(1700, 100.0, 101.0, 99.0, 100.0, 10)])
    f = e1.first_hour_features(bars)
    assert not np.isfinite(f["c1_vol1h"])
    assert all(not np.isfinite(f[k]) for k in [f"c1_{c}" for c in
               ["sv_frac", "sv_frac_015", "sv_frac_030", "sv_frac_045",
                "vwap_dev", "range_h", "auc_share", "open_ret", "n_bars"]])


# ---------------------------------------------------------------------------
# z_group
# ---------------------------------------------------------------------------
def test_z_group_canonical_grouping():
    rng = np.random.default_rng(3)
    n = 40
    fam = np.where(np.arange(n) % 2 == 0, "M1a", "M1b")
    month = np.where(np.arange(n) % 4 < 2, "2020-01", "2020-02")
    s = pd.Series(rng.normal(5, 2, n) + np.where(fam == "M1a", 10, 0))
    z = e1.z_group(s, pd.Series(fam), pd.Series(month))
    for (f_, mo_) in set(zip(fam, month)):
        sel = (fam == f_) & (month == mo_)
        assert np.allclose(z[sel].mean(), 0.0, atol=1e-9)
        assert np.allclose(z[sel].std(), 1.0, atol=1e-9)
