"""Regression tests for ``scripts/features_v2.py::_load_intraday`` (MED B).

The canonical 1m source for F2/v1b is the *v2* 1m-лейк; when a labeled
contract exists in more than one lake root, the **later** root in
``candles_roots`` must win (mirroring ``load_daily_lake``: later roots shadow
earlier ones). A labeled contract with no 1m file in any root is a hard
``SystemExit`` (never a silent empty frame).
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def script():
    spec = importlib.util.spec_from_file_location(
        "features_v2_cli", ROOT / "scripts" / "features_v2.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # type: ignore[union-attr]
    return module


def _make_1m(path: Path, marker: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 60
    begin = pd.date_range("2026-10-01 06:00", periods=n, freq="1min", tz="UTC")
    df = pd.DataFrame({
        "begin": begin,
        "open": [marker] * n,
        "high": [marker + 1.0] * n,
        "low": [marker - 1.0] * n,
        "close": [marker + 0.5] * n,
        "volume": [100] * n,
    })
    df.to_parquet(path, index=False)


def test_later_root_wins_when_file_in_both(tmp_path, script):
    v1 = tmp_path / "v1"
    v2 = tmp_path / "v2"
    _make_1m(v1 / "SiZ6" / "1m.parquet", marker=100.0)
    _make_1m(v2 / "SiZ6" / "1m.parquet", marker=200.0)  # canonical v2
    df = script._load_intraday("SiZ6", [str(v1), str(v2)])
    assert float(df["open"].iloc[0]) == 200.0  # v2 (later root) won


def test_only_v1_root_falls_back(tmp_path, script):
    v1 = tmp_path / "v1"
    v2 = tmp_path / "v2"  # no SiZ6 here
    _make_1m(v1 / "SiZ6" / "1m.parquet", marker=100.0)
    df = script._load_intraday("SiZ6", [str(v1), str(v2)])
    assert float(df["open"].iloc[0]) == 100.0


def test_missing_in_all_roots_system_exit(tmp_path, script):
    with pytest.raises(SystemExit) as exc:
        script._load_intraday("SiZ6", [str(tmp_path / "v1"), str(tmp_path / "v2")])
    assert "1m.parquet" in str(exc.value)
