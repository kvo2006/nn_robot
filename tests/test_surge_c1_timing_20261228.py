"""SURGE-3 очередь дальних — C1 5m-тайминг (T-20261228-110/AMEND-C1) — контракт-тесты.

`surge_c1_timing_20261228.py`: (1) построение 5m-карт входа (T10 = first 1m-bar на
5m-границе после решение+7′/delay-10; C15 = окно [target−5, target), sig=sign(close−open))
— байт-эквивалентно каноническому `build_hourly_entry_table(delays=(10,))`;
(2) runtime-инъекция ep (E7/T10/C15) в frozen-судью v5 (только ep меняется);
(3) reduced-книги + ворота C1 (mean/ΔCI/PBO/placebo/cost/n) + канон==RERUN (payload).

Тяжёлая data-часть (реальная панель 153u, канон + RERUN, parity vs frozen-батарея)
покрывается канон-прогоном EXP-20261228-011; здесь — лёгкие фикстуры + smoke (ADR-0043).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
for _p in ("src", "scripts", "scripts/diag"):
    sys.path.insert(0, str(ROOT / _p))

import surge_c1_timing_20261228 as c1                  # noqa: E402
from nn_robot.signal import hg_hourly_judge as hgj     # noqa: E402


# ---------------------------------------------------------------------------
# help: синтетические 1m-свечи (begin == UTC, переносимо, без DST)
# ---------------------------------------------------------------------------

def msk_time(day, minute):
    """Timestamp UTC, соответствующий MSK-минуте дня (MSK = UTC+3, без DST)."""
    return (pd.Timestamp(day) + pd.Timedelta(minutes=int(minute))
            ).tz_localize("Europe/Moscow").tz_convert("UTC")


def write_candles(tmp: Path, secid: str, days, minutes,
                  open_fn, close_fn=None, drop=()) -> Path:
    """Записать 1m (begin/open/close) для имени в tmp/<secid>/1m.parquet.

    ``drop`` — множество минут, которые намеренно НЕ пишем (пропуски баров)."""
    rows = []
    for d in days:
        for m in minutes:
            if m in drop:
                continue
            o = float(open_fn(d, m))
            c = float(close_fn(d, m)) if close_fn else o
            rows.append({"begin": msk_time(d, m), "open": o, "close": c})
    p = tmp / secid
    p.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(p / "1m.parquet", index=False)
    return p / "1m.parquet"


DAYS_W = ["2020-01-06", "2020-01-07", "2020-01-08", "2020-01-09", "2020-01-10"]
HOURS = list(range(10, 20))     # 10:00..19:00 (19 = last-hour имени => roll next-day)


def _grid(names, days, hours):
    rows = [(n, d, h) for n in names for d in days for h in hours]
    g = pd.DataFrame(rows, columns=["secid", "day", "hour"])
    g["day"] = pd.to_datetime(g["day"])
    return g


# ---------------------------------------------------------------------------
# 1) эквивалентность 5m-карт каноническому build_hourly_entry_table(delay=10)
# ---------------------------------------------------------------------------

def test_build_5m_equals_canonical_delay10(tmp_path):
    names = ["AAA", "BBB"]
    grid = _grid(names, DAYS_W, HOURS)
    offs = {"AAA": 0.0, "BBB": 17.5}
    for n in names:
        write_candles(tmp_path, n, DAYS_W, range(600, 1200),
                      open_fn=lambda d, m, _o=offs[n]: 100.0 + 0.001 * m + _o,
                      close_fn=lambda d, m, _o=offs[n]: 100.0 + 0.001 * m + _o + 0.03)
    mine = c1.build_5m_tables(grid, str(tmp_path), val_end="2020-01-10")
    canon = hgj.build_hourly_entry_table(grid, str(tmp_path), val_end="2020-01-10",
                                         delays=(10,))
    canon = canon[canon["delay_min"] == 10].drop(columns=["delay_min"]) \
        .sort_values(["secid", "day", "hour"]).reset_index(drop=True)
    mine = mine.sort_values(["secid", "day", "hour"]).reset_index(drop=True)
    assert len(mine) == len(canon) == len(grid)
    pd.testing.assert_frame_equal(
        mine[["secid", "day", "hour", "entry_open", "entry_begin_min", "has"]],
        canon[["secid", "day", "hour", "entry_open", "entry_begin_min", "has"]],
        check_dtype=False, check_exact=False, rtol=1e-9)
    # cover: плотные свечи => has=True везде, кроме last-hour последнего торгового
    # дня (overnight-roll невозможен: next_day отсутствует) — по одному на имя
    n_no_has = int((~mine["has"].to_numpy(dtype=bool)).sum())
    assert n_no_has == len(names)
    no_has = mine.loc[~mine["has"].to_numpy(dtype=bool)]
    assert set(no_has["secid"]) == set(names)
    assert bool((no_has["day"].astype(str) == DAYS_W[-1]).all())
    assert bool((no_has["hour"] == max(HOURS)).all())


# ---------------------------------------------------------------------------
# 2) C15-окно: up / down / flat / missing -> sig
# ---------------------------------------------------------------------------

def _full_minutes(day):
    return list(range(600, 1200))


def test_c15_window_directions(tmp_path):
    # день-каждый: hour 10 -> target 670; окно [665, 670): open@665, close@669.
    # Каждый case — отдельный secid (write_candles перезаписывает 1m.parquet!)
    cases = {
        "U": ("2020-01-06", 100.0, 102.0, 100.5, False),   # up
        "D": ("2020-01-07", 100.0, 98.0, 100.5, False),    # down
        "F": ("2020-01-08", 100.0, 100.0, 100.5, False),   # flat
        "M": ("2020-01-09", 100.0, 102.0, 100.5, True),    # missing 669
    }
    for sid, (day, o665, c669, o670, drop669) in cases.items():
        def o(d, m, _day=day, _o665=o665, _o670=o670):
            if (pd.Timestamp(d).date(), m) == (pd.Timestamp(_day).date(), 665):
                return _o665
            if (pd.Timestamp(d).date(), m) == (pd.Timestamp(_day).date(), 670):
                return _o670
            return 99.0
        def cl(d, m, _day=day, _c669=c669, _drop=drop669):
            if (pd.Timestamp(d).date(), m) == (pd.Timestamp(_day).date(), 669) \
                    and not _drop:
                return _c669
            return 99.0
        write_candles(tmp_path, sid, [day], _full_minutes(day), o, cl,
                      drop={669} if sid == "M" else ())
    grid = _grid(["U", "D", "F", "M"], DAYS_W, HOURS)
    t5 = c1.build_5m_tables(grid, str(tmp_path), val_end="2020-01-10")
    by = {(r.secid, str(r.day.date()), int(r.hour)): r for r in t5.itertuples(index=False)}
    up = by[("U", "2020-01-06", 10)]
    assert up.has and up.entry_open == 100.5 and int(up.c15_sig) == 1
    dn = by[("D", "2020-01-07", 10)]
    assert dn.has and int(dn.c15_sig) == -1
    fl = by[("F", "2020-01-08", 10)]
    assert fl.has and int(fl.c15_sig) == 0
    ms = by[("M", "2020-01-09", 10)]
    assert ms.has and int(ms.c15_sig) == 0


def test_c15_last_hour_roll(tmp_path):
    # hour 19 (last-hour) on 2020-01-06 -> target = next trading day 10:10 (610),
    # окно [605, 610): open@605, close@609 следующего дня
    for m in range(600, 1200):
        pass
    def o1(d, m):
        return 200.0
    write_candles(tmp_path, "L", ["2020-01-06"], _full_minutes("2020-01-06"), o1)
    def o2(d, m):
        if m == 605:
            return 50.0
        if m == 610:
            return 50.5
        return 51.0
    def c2(d, m):
        if m == 609:
            return 52.0
        return 51.0
    write_candles(tmp_path, "L", ["2020-01-07"], range(600, 640), o2, c2)
    grid = _grid(["L"], ["2020-01-06", "2020-01-07"], HOURS)
    t5 = c1.build_5m_tables(grid, str(tmp_path), val_end="2020-01-07")
    r = next(r for r in t5.itertuples(index=False) if r.hour == 19
             and str(r.day.date()) == "2020-01-06")
    assert r.has and r.entry_open == 50.5 and int(r.entry_begin_min) == 610
    assert int(r.c15_sig) == 1


def test_build_5m_pit_guard(tmp_path):
    # сетка с днём позже val_end -> AssertionError (test-период запрещён, ADR-0044)
    names = ["AAA"]
    grid_bad = _grid(names, ["2020-01-13"], HOURS)   # 2020-01-13 > val_end 2020-01-10
    existing = _grid(names, DAYS_W, HOURS)
    grid = pd.concat([existing, grid_bad], ignore_index=True)
    write_candles(tmp_path, "AAA", DAYS_W + ["2020-01-13"],
                  range(600, 1200), lambda d, m: 100.0)
    with pytest.raises(AssertionError):
        c1.build_5m_tables(grid, str(tmp_path), val_end="2020-01-10")


# ---------------------------------------------------------------------------
# 3) ep-инъекция: T10 (has-строки) и C15 (направление по sign(G))
# ---------------------------------------------------------------------------

def test_t10_entry_map_keys(tmp_path):
    names = ["AAA", "BBB"]
    grid = _grid(names, DAYS_W, HOURS)
    for n in names:
        write_candles(tmp_path, n, DAYS_W, range(600, 1200),
                      open_fn=lambda d, m: 100.0 + 0.01 * m,
                      close_fn=lambda d, m: 100.5)
    t5 = c1.build_5m_tables(grid, str(tmp_path), val_end="2020-01-10")
    ep = c1.t10_entry_map(t5)
    assert len(ep) == int(t5["has"].sum())
    # ключи — (secid, day, hour) as build_entry_map; значения — цены
    for (k1, k2, k3), v in ep.items():
        assert isinstance(k1, str)
        assert isinstance(k3, int)
        assert np.isfinite(float(v))


class _Panel:
    def __init__(self):
        self.secids = ["AAA", "BBB"]
        self.slot_day = np.array(3 * [pd.Timestamp("2020-01-06")], dtype=object)
        self.slot_hour = np.array([10, 11, 12], dtype=int)


def test_c15_entry_map_direction_filter():
    sh = {"n": 3, "m": 2, "panel": _Panel(), "col_of": {"AAA": 0, "BBB": 1}}
    t5 = pd.DataFrame([
        {"secid": "AAA", "day": pd.Timestamp("2020-01-06"), "hour": 10,
         "entry_open": 100.5, "entry_begin_min": 670, "has": True, "c15_sig": 1},
        {"secid": "BBB", "day": pd.Timestamp("2020-01-06"), "hour": 10,
         "entry_open": 90.0, "entry_begin_min": 670, "has": True, "c15_sig": -1},
        {"secid": "AAA", "day": pd.Timestamp("2020-01-06"), "hour": 11,
         "entry_open": 101.0, "entry_begin_min": 730, "has": True, "c15_sig": 1},
        {"secid": "AAA", "day": pd.Timestamp("2020-01-06"), "hour": 12,
         "entry_open": np.nan, "entry_begin_min": None, "has": False, "c15_sig": 0},
    ])
    G = np.array([
        [1.0, 1.0],      # slot 10: AAA +1 -> include (sig +1); BBB +1 vs sig -1 -> skip
        [-1.0, 0.0],     # slot 11: AAA -1 vs sig +1 -> skip
        [np.nan, np.nan],
    ], dtype=float)
    ep, st = c1.c15_entry_map(sh, G, t5)
    assert st["n_mapped"] == 3 and st["n_skip"] == 0
    assert len(ep) == 1
    assert ("AAA", pd.Timestamp("2020-01-06"), 10) in ep
    assert float(ep[("AAA", pd.Timestamp("2020-01-06"), 10)]) == 100.5
    assert len(ep) == st["n_ep"]


# ---------------------------------------------------------------------------
# 4) ворота C1 (тоевые фикстуры, seed детерминизм)
# ---------------------------------------------------------------------------

def _mk(mean, cost, mo, pbo, pval, ntr):
    idx = pd.date_range("2020-01-31", periods=len(mo), freq="ME")
    return {"book": {"mean_pct": mean, "cost_drag_pct": cost},
            "mo": pd.Series(list(mo), index=idx),
            "pbo": pbo, "mbp": {"p_value": pval, "n_perm": 128},
            "n_trades": ntr, "n_missed": 0, "n_attempts": ntr}


def _mk_variants(pbo_t10=0.1):
    s1 = [1.0 + (i % 3) for i in range(24)]
    e7 = _mk(2.0, 0.20, s1, 0.5, 0.90, 200)
    t10 = _mk(3.0, 0.21, [x + 1.0 for x in s1], pbo_t10, 0.02, 150)
    c15 = _mk(1.5, 0.19, s1, 0.4, 0.50, 120)
    return {"E7": e7, "T10": t10, "C15": c15}


def test_gates_pass():
    v = _mk_variants()
    g = c1.evaluate_gates(v["E7"], v)
    assert g["best5m_variant"] == "T10"
    assert g["gate_mean_best5m_gt_e7"] is True
    assert g["gate_delta_ci_lb_gt_0"] is True
    assert g["gate_pbo_le_02"] is True
    assert g["gate_placebo_p_le_005"] is True
    assert g["gate_cost_ok"] is True
    assert g["gate_n_trades_ge_100"] is True
    assert g["gate_pass"] is True


def test_gates_pbo_flip():
    v = _mk_variants(pbo_t10=0.5)
    g = c1.evaluate_gates(v["E7"], v)
    assert g["gate_pbo_le_02"] is False
    assert g["gate_pass"] is False


def test_gates_mean_fail():
    v = _mk_variants()
    v["T10"]["book"]["mean_pct"] = 1.5   # хуже E7
    g = c1.evaluate_gates(v["E7"], v)
    assert g["gate_mean_best5m_gt_e7"] is False
    assert g["gate_pass"] is False


# ---------------------------------------------------------------------------
# 5) канон: payload_sha детерминирован и умеет поля-эксцепции
# ---------------------------------------------------------------------------

def test_payload_sha_deterministic_and_skips():
    base = {"a": 1, "b": [1, 2], "c": {"x": np.array([1.0, 2.0])},
            "elapsed_s": 1.2, "generated_utc": "z", "payload_sha256": "zzz"}
    other = {"a": 1, "b": [1, 2], "c": {"x": np.array([1.0, 2.0])},
             "elapsed_s": 999.9, "generated_utc": "q", "payload_sha256": "yyy"}
    assert c1.payload_sha(base) == c1.payload_sha(other)
    changed = dict(base)
    changed["c"] = {"x": np.array([1.0, 3.0])}
    assert c1.payload_sha(base) != c1.payload_sha(changed)
    # детерминизм: list vs np (одни значения) — равные sha
    assert c1.payload_sha({"v": [1, 2, 3]}) == c1.payload_sha({"v": np.array([1, 2, 3])})


# ---------------------------------------------------------------------------
# 6) smoke: проводочный прогон reduced-пайплайна детерминирован (канон==RERUN)
# ---------------------------------------------------------------------------

_REQ = [ROOT / ".tmp" / "hg_hourly_300.parquet",
        ROOT / ".tmp" / "hg_hourly_entry_300.parquet"]


@pytest.mark.skipif(not all(p.exists() for p in _REQ),
                    reason="нет .tmp hourly-кэша (data-тест; вне строгого fast, ADR-0043)")
def test_smoke_main_deterministic(tmp_path):
    out = tmp_path / "smoke_c1"
    assert c1.main(["--smoke", "--out", str(out)]) == 0
    r1 = json.loads((Path(str(out) + ".payload.json")).read_text(encoding="utf-8"))
    assert c1.main(["--smoke", "--out", str(out)]) == 0
    r2 = json.loads((Path(str(out) + ".payload.json")).read_text(encoding="utf-8"))
    assert r1["payload_sha256"] == r2["payload_sha256"]
    assert r1["gate_pass"] in (True, False)
    assert set(r1["variants"]) == {"E7", "T10", "C15"}
