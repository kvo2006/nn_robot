"""E0 event-ledger tests (PLAN-20261210h, wave E0).

Two tiers:
  * fast unit tests (ex-date mapping, config, guards) -- pure / calendar-only;
  * integration tests on the frozen dividend lake + xsec panel -- the canonical
    reproduction is computed once per session (module-level lazy fixture, ~50 s)
    and asserted field-for-field.

Canonical source of truth for integration tests:
`reports/verify-events-LPNET-20261210.json` (784 train/val events).
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from nn_robot.data.events import (EventsConfig, build_events, compute_events,
                                  ex_date, expiry_calendar, rebalance_calendar,
                                  trading_days)
from nn_robot.data.transport import PROJECT_ROOT

DIV = "data/raw/dividends/RUN-20261209-153338-86195cf/dividends.parquet"
PANEL = "data/reference/xsec_panel/RUN-20261208-xsec1/panel.parquet"
CANON = "reports/verify-events-LPNET-20261210.json"


@pytest.fixture(scope="module")
def panel() -> pd.DataFrame:
    p = pd.read_parquet(PROJECT_ROOT / PANEL)
    p["day"] = pd.to_datetime(p["day"])
    return p.sort_values(["secid", "day"]).reset_index(drop=True)


@pytest.fixture(scope="module")
def cal(panel: pd.DataFrame) -> dict[str, np.ndarray]:
    return trading_days(panel)


@lru_cache(maxsize=1)
def _computed() -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    return compute_events(EventsConfig())


@pytest.fixture(scope="module")
def computed() -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    return _computed()


@pytest.fixture(scope="module")
def report(computed) -> dict:
    return computed[0]


@pytest.fixture(scope="module")
def tv(computed) -> pd.DataFrame:
    return computed[2]


# ---------------------------------------------------------------------------
# ex_date() mapping
# ---------------------------------------------------------------------------
def test_ex_date_known_sber_2024(cal):
    # lb itself is a trading day -> d_lb == lb, d_ex = following trading day
    got = ex_date(cal, "SBER", pd.Timestamp("2024-07-10"))
    assert got is not None
    _, d_lb, d_ex = got
    assert d_lb == pd.Timestamp("2024-07-10")
    assert d_ex == pd.Timestamp("2024-07-11")


def test_ex_date_sber_2021(cal):
    got = ex_date(cal, "SBER", pd.Timestamp("2021-05-11"))
    assert got is not None
    assert got[2] == pd.Timestamp("2021-05-12")


def test_ex_date_weekend_jump_to_monday(cal):
    # friday 2024-05-31 -> next trading day is monday 2024-06-03
    got = ex_date(cal, "VSMO", pd.Timestamp("2024-05-31"))
    assert got is not None
    assert got[2] == pd.Timestamp("2024-06-03")
    assert got[2].dayofweek == 0


def test_ex_date_discrete_secid_calendar(cal):
    # GEMA: d_lb 2019-12-30 -> d_ex 2020-01-03 (year/session boundary span)
    got = ex_date(cal, "GEMA", pd.Timestamp("2019-12-30"))
    assert got is not None
    assert got[1] == pd.Timestamp("2019-12-30")
    assert got[2] == pd.Timestamp("2020-01-03")


def test_ex_date_guard_no_history(cal):
    assert ex_date(cal, "SBER", pd.Timestamp("2015-01-01")) is None


def test_ex_date_guard_no_next_day(cal):
    assert ex_date(cal, "SBER", pd.Timestamp("2030-01-01")) is None


def test_ex_date_unknown_secid(cal):
    assert ex_date(cal, "NOPE99", pd.Timestamp("2024-01-01")) is None


# ---------------------------------------------------------------------------
# Event build: gap on d_ex vs record-date, yield-close relation
# ---------------------------------------------------------------------------
def test_gap_at_ex_known_sber_2024():
    from nn_robot.data.events import normalize_dividends
    div = normalize_dividends(pd.read_parquet(PROJECT_ROOT / DIV))
    panel = pd.read_parquet(PROJECT_ROOT / PANEL)
    panel["day"] = pd.to_datetime(panel["day"])
    ev = build_events(div, panel)
    row = ev[(ev["secid"] == "SBER") & (ev["d_ex"] == pd.Timestamp("2024-07-11"))]
    assert len(row) == 1
    # canonical: dyield ~10.5 %, gap at d_ex ~ -8.4 % (same order, negative)
    assert row.iloc[0]["dyield"] == pytest.approx(0.1052, abs=1e-3)
    assert row.iloc[0]["gap"] == pytest.approx(-0.0844, abs=1e-3)


def test_dyield_gap_negatively_related(report):
    # gap at d_ex tracks -yield (the whole point of the ex-date event)
    assert report["mean_gap_pct"] == pytest.approx(-1.14, abs=0.01)


def test_gap_monotone_decreasing(tv):
    qgap = tv.groupby("q")["gap"].mean()
    # Q0 (lowest yield) ~ -0.3%, Q4 (highest) materially more negative
    assert qgap.loc[4.0] < qgap.loc[0.0] - 0.005


# ---------------------------------------------------------------------------
# Canonical reproduction (integration)
# ---------------------------------------------------------------------------
def test_canonical_n_and_seg(report):
    assert report["n_raw_events"] == 1157
    assert report["raw_seg_counts"] == {"train": 628, "val": 236, "test": 293}
    assert report["n_trainval"] == 784
    assert report["tv_seg_counts"] == {"train": 574, "val": 210}


def test_canonical_all(report):
    a = report["all"]
    assert (a["R"], a["hit"]) == (0.362, 0.607)
    assert (a["R_train"], a["R_val"]) == (0.322, 0.469)
    assert (a["hit_train"], a["hit_val"]) == (0.624, 0.562)


def test_canonical_q4_top_quintile(report):
    q = report["quintiles"][4]
    assert q["n"] == 156
    assert q["yield_pct"] == 10.72
    assert q["R"] == 0.776
    assert q["R_ci95"] == [0.526, 1.026]
    assert q["hit"] == 0.731
    assert q["R_train"] == 0.757
    assert q["R_val"] == 0.844
    assert q["hit_train"] == 0.762
    assert q["hit_val"] == 0.618


def test_canonical_q0_low_quintile(report):
    q = report["quintiles"][0]
    assert q["n"] == 157
    assert q["yield_pct"] == 1.25
    assert q["R"] == 0.275
    assert q["R_ci95"] == [0.081, 0.463]
    assert q["hit"] == 0.592


def test_canonical_spearman(report):
    assert report["spearman"] == 0.1403


def test_canonical_placebo(report):
    pb = report["placebo_top"]
    assert pb["real"] == 0.776
    assert pb["mean"] == 0.499
    assert pb["q95"] == 0.623
    assert pb["p_real_ge"] == 0.002


def test_reconcile_canonical_pass(report):
    assert report["verdict"] == "PASS"
    assert report["canonical_reconcile"]["pass"] is True
    assert report["canonical_reconcile"]["issues"] == []


# ---------------------------------------------------------------------------
# Quarantine / masks / yield filter / dupe audit / calendar stubs
# ---------------------------------------------------------------------------
def test_test_quarantine_audit_bit(report):
    ab = report["audit_bits"]
    assert ab["n_test_events_read_but_never_used"] == 293
    assert ab["n_test_events_after_yield_filter"] == 285
    assert ab["test_events_in_report_aggregates"] == 0


def test_no_test_key_in_report_aggregates(report):
    assert "test" not in report["all"]
    for q in report["quintiles"].values():
        assert "test" not in q
    # raw segment counts DO list test (293) -- that is the quarantined count
    assert report["raw_seg_counts"]["test"] == 293


def test_yield_filter_counts(report):
    f = report["yield_filter"]
    assert f["n_pre_filter_trainval"] == 864
    assert f["n_dropped"] == 80
    assert f["n_dropped_le_min"] == 66
    assert f["n_dropped_ge_max"] == 14


def test_all_tv_sigma_finite_positive(tv):
    assert np.isfinite(tv["sigma"]).all()
    assert (tv["sigma"] > 0).all()


def test_dupe_audit(report):
    du = report["dupe_audit"]
    assert du["n_dupe_groups_raw"] == 23
    assert du["n_dupe_groups_trainval"] == 17
    assert du["n_distinct_co_clearing"] == 16
    assert du["n_true_lake_dup"] == 1
    # the single true lake duplicate is AQUA 2024-07-08
    assert len(du["true_lake_duplicates"]) == 1
    assert du["true_lake_duplicates"][0]["secid"] == "AQUA"


def test_calendar_stubs_report(report, computed):
    assert report["calendars"]["rebalance"]["status"] == "BLOCKED-for-data"
    assert report["calendars"]["expiry"]["status"] == "BLOCKED-for-data"
    assert rebalance_calendar()["n_events"] == 0
    assert expiry_calendar()["n_events"] == 0


def test_record_date_audit_facts(report):
    ra = report["record_date_audit"]
    assert ra["n_gap_rd"] == 784
    assert ra["mean_gap_rd_pct"] == pytest.approx(-1.19, abs=0.01)
    assert ra["n_record_date_eq_d_ex"] == 699
    assert ra["n_record_date_eq_d_lb"] == 12


def test_qcut_five_bins(computed):
    _, events, tv = computed
    assert set(tv["q"].dropna().unique()) == {0.0, 1.0, 2.0, 3.0, 4.0}
    # 13 unique secids in tv
    assert tv["secid"].nunique() == 138


# ---------------------------------------------------------------------------
# Determinism / config
# ---------------------------------------------------------------------------
def test_determinism_compute_events(computed):
    _, events, tv = computed
    r1, e1, t1 = compute_events(EventsConfig())
    assert json.dumps(r1, ensure_ascii=False, sort_keys=True) == json.dumps(
        computed[0], ensure_ascii=False, sort_keys=True)
    assert e1.equals(events)
    assert t1.equals(tv)


def test_events_row_order_unsorted(tv):
    # canonical: row order = lake order, NOT sorted by (d_ex, secid); the RNG
    # bootstrap draws depend on the intra-quintile row order, and the exact
    # canonical CI/placebo [(0.526,1.026) / 0.499/0.623/0.002] are only
    # reproduced with this ordering (a sort breaks them).
    t = tv["d_ex"].astype("int64").to_numpy()
    assert not np.array_equal(t, np.sort(t))


def test_config_defaults():
    cfg = EventsConfig()
    assert cfg.yield_min == 0.003
    assert cfg.yield_max == 0.20
    assert cfg.n_quintiles == 5
    assert cfg.bootstrap_b == 2000
    assert cfg.placebo_perm == 500
    assert cfg.rng_seed == 20261210


def test_config_from_yaml():
    cfg = EventsConfig.from_yaml("configs/events.yaml")
    assert cfg.dividends == str(DIV)
    assert cfg.panel == str(PANEL)
    assert cfg.canonical_report == str(CANON)


def test_config_invalid_bounds():
    with pytest.raises(ValueError):
        EventsConfig(yield_min=-0.1)
    with pytest.raises(ValueError):
        EventsConfig(yield_max=1.5)


def test_canonical_report_file_readable():
    p = PROJECT_ROOT / CANON
    assert p.exists()
    data = json.loads(p.read_text(encoding="utf-8"))
    assert data["n_trainval"] == 784
    assert data["quintiles"]["4"]["R"] == 0.776
