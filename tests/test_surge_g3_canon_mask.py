"""G3 canonical-measurement mask tests (PLAN-20261229-goal3, step G3).

Покрывают чистые функции маски корпоративных действий из белого списка G2
(`table.json`): отбор событий type ∈ {split, consolidation} c исключением
big_dividend и имён вне панели, нахождение слотов по календарному дню, копию
панели с обнулёнными барами (NaN OHLC + valid=False), маскировку скор-матрицы
на слотах события и гарантию n_test=0 (assert в сценарии). Без тяжёлых данных —
сетевых фикстур нет, используется только синтетический панель-срез.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from nn_robot.signal.hg_hourly_judge import build_hourly_panels

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "diag" / "surge_g3_canon_20261229.py"


@pytest.fixture(scope="module")
def g3():
    spec = importlib.util.spec_from_file_location("surge_g3", str(SCRIPT))
    mod = importlib.util.module_from_spec(spec)
    sys.modules["surge_g3"] = mod
    spec.loader.exec_module(mod)
    return mod


def _table():
    """Подмножество table.json: split/consolidation + big_dividend + имя вне panel."""
    return [
        {"secid": "BELU", "date": "2024-08-22", "type": "split", "ratio": 6.5546},
        {"secid": "VTBR", "date": "2024-07-15", "type": "consolidation", "ratio": 0.0002},
        {"secid": "GMKN", "date": "2024-04-08", "type": "split", "ratio": 98.4179},
        {"secid": "CNTL", "date": "2019-06-18", "type": "big_dividend", "ratio": None},
        {"secid": "GEMA", "date": "2024-02-08", "type": "split", "ratio": 8.2002},
    ]


# 1. отбор событий: только split/consolidation, big_dividend исключён

def test_maskable_events_filters_types_and_uses_panel_names(g3):
    panel_secids = ["A", "BELU", "VTBR", "GMKN", "CNTL", "Z"]   # GEMA/CNTL... CNTL в panel
    ms = g3.maskable_events(_table(), panel_secids)
    keys = [(e["secid"], e["date"]) for e in ms]
    # big_dividend (CNTL) исключён; GEMA нет в panel_secids -> исключён
    assert keys == [("BELU", "2024-08-22"), ("GMKN", "2024-04-08"),
                    ("VTBR", "2024-07-15")]
    assert all(e["type"] in {"split", "consolidation"} for e in ms)
    assert all(ms[i]["ratio"] is not None for i in range(len(ms)))


# 2. нахождение слотов по календарному дню события

def test_event_slots_finds_all_day_slots(g3):
    secids = ["A", "BELU"]
    slot_day = [pd.Timestamp("2024-08-21"), pd.Timestamp("2024-08-22"),
                pd.Timestamp("2024-08-22"), pd.Timestamp("2024-08-23")]
    evs = [{"secid": "BELU", "date": "2024-08-22", "type": "split", "ratio": 1.0}]
    es = g3.event_slots(secids, slot_day, evs)
    assert len(es) == 1
    assert es[0]["col"] == 1 and es[0]["n"] == 2 and es[0]["slots"] == [1, 2]
    # имя вне secids -> событие без колонки (пропущено)
    es2 = g3.event_slots(["A"], slot_day, evs)
    assert es2 == []


# 3. копия панели: NaN OHLC + valid=False ТОЛЬКО на слотах события

def _tiny_panel():
    rows = []
    days = [pd.Timestamp("2024-08-21"), pd.Timestamp("2024-08-22")]
    for d in days:
        for hh in (10, 11, 12):
            rows.append(("A", d.date(), hh, 100.0, 101.0, 99.0, 100.5, 1e7, 1.0))
            rows.append(("BELU", d.date(), hh, 50.0, 51.0, 49.0, 50.5, 1e6, 1.0))
    df = pd.DataFrame(rows, columns=["secid", "day", "hour", "open", "high", "low",
                                     "close", "value", "h_bp"])
    df["day"] = pd.to_datetime(df["day"])
    return build_hourly_panels(df)


def test_masked_panel_copy_nulls_only_event_slots(g3):
    panel = _tiny_panel()
    es = g3.event_slots(list(panel.secids), list(panel.slot_day),
                        [{"secid": "BELU", "date": "2024-08-22",
                          "type": "split", "ratio": 6.0}])
    assert len(es) == 1 and es[0]["n"] == 3
    pm = g3.masked_panel_copy(panel, es)
    col = panel.secids.index("BELU")
    slot_rows = [i for i, d in enumerate(panel.slot_day)
                 if pd.Timestamp(d) == pd.Timestamp("2024-08-22")]
    other = [i for i, d in enumerate(panel.slot_day)
             if pd.Timestamp(d) != pd.Timestamp("2024-08-22")]
    # исходная панель не мутирована
    assert np.isfinite(np.asarray(panel.close)[slot_rows, col]).any()
    # событийные слоты обнулены во всех OHLC + valid=False
    assert not np.isfinite(np.asarray(pm.close)[slot_rows, col]).any()
    assert not np.isfinite(np.asarray(pm.open)[slot_rows, col]).any()
    assert not np.isfinite(np.asarray(pm.high)[slot_rows, col]).any()
    assert not np.isfinite(np.asarray(pm.low)[slot_rows, col]).any()
    assert not np.asarray(pm.valid)[slot_rows, col].any()
    # остальные слоты/имена — без изменений
    np.testing.assert_array_equal(np.asarray(pm.close)[other, col],
                                  np.asarray(panel.close)[other, col])
    np.testing.assert_array_equal(np.asarray(pm.close)[:, panel.secids.index("A")],
                                  np.asarray(panel.close)[:, panel.secids.index("A")])
    assert list(pm.secids) == list(panel.secids) and len(pm.hidx) == len(panel.hidx)


# 4. маскировка скор-матрицы на слотах события

def test_mask_score_events_nulls_event_slots_only(g3):
    G = np.ones((5, 2), dtype=np.float64)
    es = [{"col": 1, "slots": [1, 3], "n": 2}]
    out = g3.mask_score_events(G, es)
    assert np.isnan(out[1, 1]) and np.isnan(out[3, 1])
    assert np.isfinite(out[0, 1]).all() and np.isfinite(out[2, 1]).all()
    assert np.isfinite(out[:, 0]).all()
    assert np.isfinite(G[1, 1]).all(), "исходная матрица не мутирована"


# 5. количество обнулённых слотов по именам

def test_mask_slots_by_name_counts(g3):
    es = [{"secid": "BELU", "n": 14}, {"secid": "VTBR", "n": 14},
          {"secid": "GMKN", "n": 14}]
    assert g3.mask_slots_by_name(es) == {"BELU": 14, "VTBR": 14, "GMKN": 14}


# 6. контроль входа судьи: на замаскированных слотах сделок быть не должно

def test_mask_entry_violations_flags_entries_on_masked_days(g3):
    es = [{"secid": "BELU", "date": "2024-08-22", "n": 14}]
    hidx = pd.to_datetime([pd.Timestamp("2024-08-22 10:00"),
                           pd.Timestamp("2024-08-22 11:00"),
                           pd.Timestamp("2024-08-23 10:00")])
    tg = [{"s0": 0, "secid": "BELU", "why": "sl"},
          {"s0": 2, "secid": "BELU", "why": "tp"}]
    viol = g3.mask_entry_violations(tg, hidx, es)
    assert len(viol) == 1 and viol[0]["slot"] == 0
    tg_ok = [{"s0": 2, "secid": "BELU", "why": "tp"},
             {"s0": 0, "secid": "A", "why": "sl"}]
    assert g3.mask_entry_violations(tg_ok, hidx, es) == []


# 7. n_test=0 assert присутствует в сценарии (ADR-0044; 3×2-аудит)

def test_script_asserts_n_test_zero(g3):
    src = SCRIPT.read_text(encoding="utf-8")
    assert '"n_test_in_aggregates"] == 0' in src, "в сценарии нет assert n_test==0"


# 8. whitelist-константа совпадает с фактическим table.json (белый список G2)

def test_whitelist_sha256_constant_matches_file(g3):
    import hashlib
    from pathlib import Path
    p = ROOT / "data" / "reference" / "corp_actions" / "RUN-g2" / "table.json"
    actual = hashlib.sha256(p.read_bytes()).hexdigest()
    assert g3.WHITELIST_SHA256 == actual
    assert actual == "1557d99cc63ce5e132d7fe24a8eb54002e1bd348308ec69a4ea1eff0a7ff53fa"


# 9. --universe обязателен (live-build НЕ нужен): без него — SystemExit до расчётов

def test_main_requires_universe_flag(g3, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["surge_g3_canon_20261229.py"])
    with pytest.raises(SystemExit):
        g3.main()
