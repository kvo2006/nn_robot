"""Synthetic tests for ``scripts/rn_tests.py`` (TASK-B, W3 q_rn harness T-20261206-03).

Покрывает чистые функции: сегментные маски, Wilson CI, (a) калибровку (децили +
Brier/skill/slope) на ручном случае, (4) сокращённый W2-гейт q_rn_ratio (перфектный
предиктор / отсутствие сигнала / вырождение одной стороны), парсинг (c) отчёта
w1_lift_harness.py, формы CLI под ``--dry-run`` и интеграционный «test не используется».
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from scripts.rn_tests import (
    assemble_report,
    build_w1_cli,
    calibration_stats,
    load_block,
    main,
    parse_w1_report,
    reduced_w2_ratio,
    segment_masks,
    w1_json_path,
    wilson_ci,
)

# ---------------------------------------------------------------------------
# сегментные маски (границы из PLAIN-20261206)
# ---------------------------------------------------------------------------


def test_segment_masks_partition() -> None:
    days = np.array([
        "2024-07-26",      # TRAIN_END -> train
        "2024-07-25",      # train
        "2025-09-26",      # VAL_END -> val
        "2025-09-25",      # val
        "2025-09-27",      # test
        "2026-01-15",      # test
    ], dtype="datetime64[ns]")
    tr, va, te = segment_masks(days)
    assert tr.tolist() == [True, True, False, False, False, False]
    assert va.tolist() == [False, False, True, True, False, False]
    assert te.tolist() == [False, False, False, False, True, True]
    # дизъюнктны и полны
    assert not (tr & va).any() and not (tr & te).any() and not (va & te).any()
    assert (tr | va | te).all()


# ---------------------------------------------------------------------------
# Wilson CI
# ---------------------------------------------------------------------------


def test_wilson_ci_known_values() -> None:
    lo4, hi4 = wilson_ci(4, 4)
    assert lo4 == pytest.approx(0.510100, abs=1e-4)
    assert hi4 == pytest.approx(1.0, abs=1e-9)
    lo6, hi6 = wilson_ci(60, 100)
    assert lo6 == pytest.approx(0.502001, abs=1e-4)
    assert hi6 == pytest.approx(0.690600, abs=1e-4)


def test_wilson_ci_invalid() -> None:
    with pytest.raises(ValueError):
        wilson_ci(0, 0)
    with pytest.raises(ValueError):
        wilson_ci(6, 5)


# ---------------------------------------------------------------------------
# (a) калибровка q_rn_long vs y_long на val
# ---------------------------------------------------------------------------


def test_calibration_stats_hand_computed() -> None:
    # q далёкие, y идеально следует: 4 строки q=0.1->y=0, 4 строки q=0.9->y=1
    q = np.array([0.1] * 4 + [0.9] * 4)
    y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    r = calibration_stats(q, y)
    assert r["n"] == 8
    assert r["base"] == pytest.approx(0.5)
    assert r["brier"] == pytest.approx(0.01)
    assert r["brier_base"] == pytest.approx(0.25)
    assert r["skill"] == pytest.approx(0.96)
    assert r["slope"] == pytest.approx(1.25)
    assert r["gate_a"] is True
    nonempty = {d["bin"]: d for d in r["deciles"] if d["n"] > 0}
    assert set(nonempty) == {0, 5}
    assert nonempty[0]["mean_y"] == pytest.approx(0.0)
    assert nonempty[0]["mean_q"] == pytest.approx(0.1)
    assert nonempty[5]["mean_y"] == pytest.approx(1.0)
    assert nonempty[5]["mean_q"] == pytest.approx(0.9)


def test_calibration_stats_flat_gate_false() -> None:
    # константный q=0.5: skill=0, slope недоступен -> gate False
    q = np.full(8, 0.5)
    y = np.array([0, 0, 0, 1, 1, 0, 1, 1])
    r = calibration_stats(q, y)
    assert r["skill"] == pytest.approx(0.0)
    assert np.isnan(r["slope"])
    assert r["gate_a"] is False


def test_calibration_stats_empty_and_all_nan_gate_false() -> None:
    # пустой / полностью NaN вход больше НЕ кидает: это легитимное состояние
    # (val без котируемой поверхности) -> честный «no data», gate False.
    r0 = calibration_stats(np.array([]), np.array([]))
    assert r0["n"] == 0 and r0["gate_a"] is False
    r1 = calibration_stats(np.array([np.nan] * 5), np.array([0, 1, 0, 1, 0]))
    assert r1["n"] == 0 and r1["gate_a"] is False


def test_calibration_stats_drops_nan_pairs() -> None:
    # регрессия: смешанный NaN (реальный rn.parquet имеет ~17% NaN покрытия в
    # val) НЕ должен портить Brier/квантили/децили — NaN отбрасываются попарно.
    q = np.array([0.1, 0.9, np.nan, 0.1, np.nan, 0.9])
    y = np.array([0, 1, 1, 0, 0, 1])
    r = calibration_stats(q, y)
    assert r["n"] == 4                    # только конечные пары
    assert r["brier"] == pytest.approx(0.01)
    assert r["base"] == pytest.approx(0.5)
    assert r["skill"] == pytest.approx(0.96)
    assert r["slope"] == pytest.approx(1.25)
    assert r["gate_a"] is True


# ---------------------------------------------------------------------------
# (4) сокращённый W2-гейт q_rn_ratio (val, dy-строки)
# ---------------------------------------------------------------------------


def _ratio_frame(predictive: bool) -> pd.DataFrame:
    days = [f"2024-{m:02d}-15" for m in range(8, 13)]
    rows = []
    if predictive:
        # ratio>=1 -> long-win, ratio<1 -> short-win; внутри дня по 2/2
        for i, d in enumerate(days):
            rows += [(f"C{i}", d, 1.1, 1, 0), (f"C{i}", d, 1.9, 1, 0),
                     (f"C{i}", d, 0.7, 0, 1), (f"C{i}", d, 0.3, 0, 1)]
    else:
        rng = np.random.default_rng(7)
        for i, d in enumerate(days):
            for _ in range(8):
                yl = int(rng.integers(0, 2))
                ys = int(rng.integers(0, 2))
                if yl == ys:
                    ys = 1 - yl
                rows.append((f"C{i}", d, float(rng.uniform(0.2, 1.8)), yl, ys))
    df = pd.DataFrame(rows, columns=["contract_id", "day", "q_rn_ratio", "y_long", "y_short"])
    df["day"] = pd.to_datetime(df["day"])
    return df


def test_reduced_w2_ratio_perfect_predictor_gate() -> None:
    r = reduced_w2_ratio(_ratio_frame(predictive=True))
    assert r["n"] == 20
    assert r["n_days"] == 5
    assert r["accuracy"] == pytest.approx(1.0)
    assert r["n_correct"] == 20
    assert r["wilson_ci_95"][0] == pytest.approx(0.838870, abs=1e-4)
    assert r["p_within_day"] == pytest.approx(0.001)
    assert r["gate_4"] is True


def test_reduced_w2_ratio_no_signal_gate_false() -> None:
    r = reduced_w2_ratio(_ratio_frame(predictive=False))
    assert r["accuracy"] == pytest.approx(0.5, abs=1e-9)
    assert r["p_within_day"] > 0.05
    assert r["gate_4"] is False


def test_reduced_w2_ratio_single_day_single_valued() -> None:
    # признак константен внутри дня -> внутри-дневная перестановка ничего не
    # меняет (null вырожден, распределение одноточечное) -> p = 1.0, gate False
    df = pd.DataFrame({
        "contract_id": ["C0"] * 4,
        "day": pd.to_datetime(["2025-01-15"] * 4),
        "q_rn_ratio": [1.2, 1.2, 1.2, 1.2],
        "y_long": [1, 1, 1, 1],
        "y_short": [0, 0, 0, 0],
    })
    r = reduced_w2_ratio(df)
    assert r["accuracy"] == pytest.approx(1.0)
    assert r["p_within_day"] == pytest.approx(1.0)
    assert r["null_std"] == pytest.approx(0.0)
    assert r["gate_4"] is False  # внутри-дневный null неотличим от наблюдённого


def test_reduced_w2_ratio_missing_columns() -> None:
    df = pd.DataFrame({"y_long": [1], "y_short": [0]})
    with pytest.raises(ValueError):
        reduced_w2_ratio(df)


# ---------------------------------------------------------------------------
# (c) verbatim W1-гейт: CLI-формы и парсинг отчёта
# ---------------------------------------------------------------------------


def test_build_w1_cli_forms() -> None:
    form_long = build_w1_cli(__import__("pathlib").Path("x.parquet"),
                             __import__("pathlib").Path("labels"), "long")
    assert form_long["side"] == "long"
    assert "--block-name" in form_long["argv"] and "RN" in form_long["argv"]
    assert "--block" in form_long["argv"] and "x.parquet" in form_long["argv"]
    assert "--side" in form_long["argv"] and "long" in form_long["argv"]
    assert "--run-id" in form_long["argv"] and "W1-RN-ALL-long" in form_long["argv"]
    assert "--out-prefix" in form_long["argv"] and "reports/w1-RN-long" in form_long["argv"]
    assert "--labels-dir" in form_long["argv"]
    assert form_long["display"].startswith(".\\scripts\\run.ps1")
    form_short = build_w1_cli(__import__("pathlib").Path("x.parquet"),
                              __import__("pathlib").Path("labels"), "short")
    assert "W1-RN-ALL-short" in form_short["argv"]
    assert "reports/w1-RN-short" in form_short["argv"]


def test_w1_json_path_matches_harness_naming() -> None:
    """A2 MATERIAL fix (2026-12-06): the harness writes
    ``w1-RN-<side>-RN-<side>-<run_id>.json`` (out-prefix already carries the
    side), but w1_json_path used to look for ``w1-RN-RN-<side>-...`` -- so the
    integrated (c) gate never located its own report.  Regression locks the
    naming to what w1_lift_harness.py actually writes.
    """
    out = Path("reports")
    p_long = w1_json_path(out, "w1-RN", "long", "W1-RN-ALL-long")
    assert p_long.name == "w1-RN-long-RN-long-W1-RN-ALL-long.json"
    p_short = w1_json_path(out, "w1-RN", "short", "W1-RN-ALL-short")
    assert p_short.name == "w1-RN-short-RN-short-W1-RN-ALL-short.json"
    # side is NOT yet inside the passed prefix_name -> mismatch would reproduce
    bad = out / f"w1-RN-RN-long-W1-RN-ALL-long.json"
    assert p_long != bad


def test_build_w1_cli_roundtrip_json_path() -> None:
    """build_w1_cli --out-prefix 'reports/w1-RN-<side>' + w1_json_path must
    point at the exact file the harness writes for that form (A2 fix)."""
    form = build_w1_cli(Path("x.parquet"), Path("labels"), "long")
    out_prefix = form["argv"][form["argv"].index("--out-prefix") + 1]
    assert out_prefix == "reports/w1-RN-long"
    run_id = form["argv"][form["argv"].index("--run-id") + 1]
    jp = w1_json_path(Path("reports"), "w1-RN", "long", run_id)
    # harness: {prefix.name}-{block}-{side}-{run_id}.json with prefix.name=w1-RN-long
    assert jp.name == f"w1-RN-long-RN-long-{run_id}.json"


def test_parse_w1_report_aggregates() -> None:
    payload = {
        "meta": {"side": "long", "block": "RN", "run_id": "W1-RN-ALL-long"},
        "segments": {"confirm": {"global_base_cost_ok": 0.4}},
        "cells": [
            {"id": "a|rn_f1|lo", "feature": "rn_f1", "bin": "lo", "n": 100,
             "n_cost_ok": 90, "lift": 1.05, "p_perm": 0.20,
             "wfcv": {"n_folds": 5, "n_computable": 5, "n_pos": 5, "pass_pos": False},
             "gate": False},
            {"id": "a|rn_f1|hi", "feature": "rn_f1", "bin": "hi", "n": 90,
             "n_cost_ok": 80, "lift": 1.30, "p_perm": 0.01,
             "wfcv": {"n_folds": 5, "n_computable": 5, "n_pos": 4, "pass_pos": True},
             "gate": True},
            {"id": "a|rn_f1|_na", "feature": "rn_f1", "bin": "_na", "n": 5,
             "n_cost_ok": 5, "lift": None, "p_perm": None, "wfcv": {}, "gate": False},
        ],
        "max_cell_null_confirm": {"emp_p": 0.002},
        "verdict": {"block_accepted": True, "n_passing_cells": 1},
    }
    p = parse_w1_report(payload)
    assert p["side"] == "long" and p["block"] == "RN"
    assert p["confirm_global_base_cost_ok"] == pytest.approx(0.4)
    assert p["max_cell_null_confirm"]["emp_p"] == pytest.approx(0.002)
    assert p["verdict"]["n_passing_cells"] == 1
    assert len(p["features"]) == 1
    f = p["features"][0]
    assert f["feature"] == "rn_f1"
    assert f["max_lift"] == pytest.approx(1.30)
    assert f["max_lift_bin"] == "hi"
    assert f["n_passing"] == 1
    # _na-корзина не считается ячейкой подписи
    assert len(f["cells"]) == 2


def test_dry_run_cli_prints_forms(tmp_path) -> None:
    rc = main(["--block", "dummy.parquet", "--run-id", "test-dry",
               "--dry-run", "--out-dir", str(tmp_path)], )
    assert rc == 0
    rep = json.loads((tmp_path / "rn-tests-test-dry.json").read_text(encoding="utf-8"))
    assert rep["dry_run"] is True
    cmds = rep["c_w1_gate"]["commands"]
    assert len(cmds) == 2  # long + short
    assert all(cmd.startswith(".\\scripts\\run.ps1") for cmd in cmds)
    assert any("--side short" in cmd for cmd in cmds)
    assert rep["c_w1_gate"]["status"] == "dry-run"
    assert "RN" in rep["c_w1_gate"]["w1_whitelist_note"]


# ---------------------------------------------------------------------------
# интеграция: блок + метки + front — «test не используется»
# ---------------------------------------------------------------------------


def _labeled_df(poison_basis: float) -> pd.DataFrame:
    """Long/short-лейблы: 2 train, 2 val, 2 test (test — «отравленные»)."""
    return pd.DataFrame({
        "contract_id": ["SiH6", "RIH6", "SiH6", "RIH6", "SiH6", "RIH6"],
        "day": np.array(["2024-07-26", "2024-07-26", "2025-09-26", "2025-09-26",
                         "2026-01-15", "2026-01-15"], dtype="datetime64[ns]"),
        "y": [1, 0, 1, 0, 0, 0],
        "atr_pct": [0.02, 0.03, 0.02, 0.03, 0.02, 0.03],
    })


def _block_df() -> pd.DataFrame:
    rows = [
        ("SiH6", "2024-07-26", 0.8, 0.2, 1.1),
        ("RIH6", "2024-07-26", 0.3, 0.7, 0.5),
        ("SiH6", "2025-09-26", 0.9, 0.1, 1.2),
        ("RIH6", "2025-09-26", 0.1, 0.9, 0.4),
        # test-строки «отравлены»: q_long=1.0 при y=0, ratio противоположен истине
        ("SiH6", "2026-01-15", 1.0, 0.0, 0.2),
        ("RIH6", "2026-01-15", 1.0, 0.0, 1.5),
    ]
    df = pd.DataFrame(rows, columns=["contract_id", "day",
                                     "q_rn_long", "q_rn_short", "q_rn_ratio"])
    df["day"] = pd.to_datetime(df["day"]).dt.tz_localize(None) \
        .dt.normalize().to_numpy(dtype="datetime64[ns]")
    return df


def test_assemble_report_test_not_used(tmp_path) -> None:
    long_df = _labeled_df(1.0)
    short_df = _labeled_df(1.0).assign(y=_labeled_df(1.0)["y"].map(lambda v: 1 - v))
    block = _block_df()
    block_path = tmp_path / "block.parquet"
    block.to_parquet(block_path, index=False)
    front = pd.DataFrame({"secid": ["SiH6", "RIH6"], "asset": ["Si", "RI"]})

    res = assemble_report("test", block_path, block, long_df, short_df, front,
                          {"dry_run": False, "status": "run", "sides": {}})

    # (a) только val-строки (n=2), не val+test (n=4): отравленный test исключён
    cal = res["a_calibration"]
    assert cal["n"] == 2
    assert cal["base"] == pytest.approx(0.5)
    assert cal["brier"] == pytest.approx(0.01)
    assert cal["skill"] == pytest.approx(0.96)
    assert cal["gate_a"] is True

    # (4) только val dy-пары: n=2, accuracy 1.0 (test-пары дали бы 0.75)
    r4 = res["r4_reduced_w2"]
    assert r4["n"] == 2
    assert r4["accuracy"] == pytest.approx(1.0)
    # n мал и val = один день: внутри-дневный null не может подтвердить (p≈0.5)
    assert not r4["gate_4"]

    # сегменты: 2 train / 2 val / 2 test на сторону, test только для сводки
    seg = res["segments"]
    assert seg["long"]["n_train"] == 2 and seg["long"]["n_val"] == 2 \
        and seg["long"]["n_test"] == 2
    assert seg["short"]["n_train"] == 2 and seg["short"]["n_val"] == 2 \
        and seg["short"]["n_test"] == 2
    assert res["test_status"] == "not used"


def test_load_block_missing_column(tmp_path) -> None:
    bad = tmp_path / "bad.parquet"
    pd.DataFrame({"contract_id": ["A"], "day": pd.to_datetime(["2024-01-15"]),
                  "q_rn_long": [0.5]}).to_parquet(bad, index=False)
    with pytest.raises(ValueError):
        load_block(bad)


# ---------------------------------------------------------------------------
# регрессии A2 MATERIAL (VER-20261206-002, 2026-12-06)
# ---------------------------------------------------------------------------


def test_resolve_out_root_smoke_never_touches_canonical() -> None:
    """A2 fix: --smoke-limit must NOT overwrite the frozen canonical block
    (RN/v1/rn.parquet). Smoke output lands in a throwaway SMOKE-<run_id> dir;
    full runs keep the canonical path."""
    from scripts.build_rn import resolve_out_root

    base = Path("data/processed/features_v4")
    canon = resolve_out_root(base, "RN", "v1", smoke=False, run_id="CANON")
    assert canon == base / "RN" / "v1"
    smoke = resolve_out_root(base, "RN", "v1", smoke=True, run_id="SMOKE-A2")
    assert smoke == base / "RN" / "v1" / "SMOKE-SMOKE-A2"
    assert canon != smoke
    assert "SMOKE-" in smoke.name or smoke != canon
