"""G5 R5 ансамбль класс — быстрый гейт (T-20261230-G5, ADR-0043).

Tier 1 (всегда, CPU, чистая математика — без датасета и без скоров):
* реестр = ровно 2 конфига {ens_equal, ens_parcorr} (DSR-2, пре-рег R5);
* z-score нормировка легов (μ=0, σ=1 по OOF-региону; дегенерат → ValueError);
* формула весов parcorr: ρ̄_i = mean pairwise Pearson; w ∝ max(0, 1−ρ̄);
  вырождение (все ρ=1) → равные веса;
* NaN-композиция: cover сохранён, среднее по конечным, взвешенное пере-нормируется
  по конечному подмножеству, пусто → NaN;
* вердикт T-20261230-G5 (r_w≥50 ∧ mean>0 ∧ ≥5/7 лет).

Tier 2 (skipif без готовых скоров): read-only загрузка 12 легов — shape, ИДЕНТИЧНОСТЬ
масок (OOF-регион 666 379), ключ 'G'. В замороженные данные не пишем (ADR-0071).
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/diag/g5_train_r5_ens_20261230.py"
SCORE_DIRS = [
    ROOT / "reports/g5-r1r2-20261230-scores",
    ROOT / "reports/g5-r3-mlp-20261230-scores",
    ROOT / "reports/g5-r4-seq-20261230-scores",
]
HAVE_SCORES = all(
    any(p.is_file() for p in d.glob("*.S.npz")) for d in SCORE_DIRS)
needs_scores = pytest.mark.skipif(not HAVE_SCORES, reason="g5 leg scores absent")


@pytest.fixture(scope="module")
def r5m():
    spec = importlib.util.spec_from_file_location(
        "g5_train_r5_ens_20261230", str(SCRIPT))
    mod = importlib.util.module_from_spec(spec)
    sys.modules["g5_train_r5_ens_20261230"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_config_registration_dsr(r5m):
    """DSR: ровно 2 конфига (равный, парный-корр), 1 сид = 2 триала."""
    assert tuple(r5m.CONFIGS) == ("ens_equal", "ens_parcorr")
    assert len(r5m.CONFIGS) == 2
    assert len(r5m.POOL) == 12                       # 6 R1/R2 + 4 R3 + 2 R4
    cls = [c for _t, c in r5m.POOL]
    assert cls.count("R1") == 4 and cls.count("R2") == 2
    assert cls.count("R3") == 4 and cls.count("R4") == 2
    assert len(set(t for t, _c in r5m.POOL)) == 12   # уникальные тэги


def test_zscore_normalizes(r5m):
    """z-score: mean≈0, std≈1 по OOF-региону; константа → ValueError."""
    rng = np.random.default_rng(3)
    vecs = {"a": rng.normal(5.0, 2.0, size=1000),
            "b": rng.normal(-1.0, 0.5, size=1000)}
    z = r5m.zscore_legs(vecs, 1000)["z"]
    for t in ("a", "b"):
        assert abs(float(np.mean(z[t]))) < 1e-9
        assert abs(float(np.std(z[t])) - 1.0) < 1e-9
    # константный лег — дегенерат
    with pytest.raises(ValueError):
        r5m.zscore_legs({"c": np.zeros(10)}, 10)


def test_parcorr_weights_formula(r5m):
    """Формула: w ∝ max(0, 1 − ρ̄); высококорр → малый вес, декорр → больший."""
    tags = ["a", "b", "c"]
    rng = np.random.default_rng(7)
    base = rng.normal(size=5000)
    z = {"a": base,                                   # a==b (корр 1)
         "b": base.copy(),
         "c": rng.normal(size=5000)}                  # c независим
    pw = r5m.parcorr_weights(z, tags)
    w = pw["w"]
    rho_bar = pw["rho_bar"]
    # ρ̄ совпадает с (1/2)Σ_{j≠i} ρ
    R = np.corrcoef(np.stack([z[t] for t in tags], 1).T)
    for i in range(3):
        assert abs(rho_bar[i] - ((R.sum(1) - R[i, i]) / 2)[i]) < 1e-9
    # декоррелированный c получает больший вес, чем избыточные a/b
    assert w[2] > w[0] and w[2] > w[1]
    assert abs(w.sum() - 1.0) < 1e-9
    assert (w >= 0).all()


def test_parcorr_weights_all_correlated_fallback(r5m):
    """Все ρ=1 (идентичные леги) → вырождение → равные веса (fallback)."""
    rng = np.random.default_rng(11)
    v = rng.normal(size=100)
    tags = ["a", "b", "c"]
    pw = r5m.parcorr_weights({"a": v, "b": v.copy(), "c": v.copy()}, tags)
    assert pw["degenerate_fallback"] is True
    assert np.allclose(pw["w"], 1.0 / 3)


def _mini_gs(mask, vals):
    """Синтетический 'Gs' compose: z-векторы по индексам общих ячеек."""
    n = int(mask.sum())
    vecs = {}
    for name, arr in vals.items():
        v = np.full(n, np.nan)
        v[arr["idx"]] = arr["z"]
        vecs[name] = {"z": v}
    return vecs


def test_compose_equal_nan_rule(r5m):
    """NaN-композиция (равные): среднее по конечным; cover сохранён; пусто → NaN.
    Выход CS-центрирован: G = uncentered − по-слотовое среднее (канон cs_center)."""
    mask = np.zeros((1, 3), dtype=bool)
    mask[0, :] = True
    Gs = {
        "a": {"z": np.array([1.0, 2.0, np.nan])},     # конечен в 0,1
        "b": {"z": np.array([np.nan, 4.0, 6.0])},     # конечен в 1,2
    }
    G, n_fin = r5m.compose(Gs, ["a", "b"], None, mask)
    # uncentered = [1, 3, 6] (среднее по конечным); offset = mean = 10/3
    offset = 10.0 / 3.0
    assert G[0, 0] == pytest.approx(1.0 - offset)      # только a
    assert G[0, 1] == pytest.approx(3.0 - offset)      # обе: (2+4)/2
    assert G[0, 2] == pytest.approx(6.0 - offset)      # только b
    assert n_fin == int(mask.sum())                    # cover сохранён

    # слот без общих ячеек → NaN (полностью пустая строка)
    mask2 = np.zeros((2, 3), dtype=bool)
    mask2[0, :] = True
    G2, n2 = r5m.compose(Gs, ["a", "b"], None, mask2)
    assert n2 == 3
    assert np.isnan(G2[1, :]).all()


def test_compose_weighted_renorm_over_finite(r5m):
    """Взвешенные: веса пере-нормируются по конечному подмножеству ячейки."""
    mask = np.zeros((1, 3), dtype=bool)
    mask[0, :] = True
    Gs = {
        "a": {"z": np.array([1.0, 2.0, np.nan])},
        "b": {"z": np.array([np.nan, 4.0, 6.0])},
    }
    w = np.array([0.25, 0.75])
    G, n_fin = r5m.compose(Gs, ["a", "b"], w, mask)
    # uncentered: [1, 0.25·2+0.75·4=3.5, 6]; offset = 3.5
    # (не-renorm дал бы на ячейках-одиночках 0.25 и 0.75, а не 1 и 6)
    assert G[0, 0] == pytest.approx(1.0 - 3.5)         # только a → вес a нормируется к 1
    assert G[0, 1] == pytest.approx(3.5 - 3.5)         # обе конечны
    assert G[0, 2] == pytest.approx(6.0 - 3.5)         # только b
    assert n_fin == 3


def test_verdict_gate(r5m):
    def row(mean, rw, years):
        return {"book_adj": {"mean_pct": mean, "r_w_bp": rw},
                "by_year": {str(y): {"mean_pct": m} for y, m in years.items()}}
    rows = {"ens_equal": row(1.0, 60.0, {"2019": 1.0, "2020": 1.0, "2021": 1.0,
                                         "2022": 1.0, "2023": 1.0,
                                         "2024": 0.0, "2025": -1.0})}
    assert r5m.verdict(rows)["pass"] is True
    assert r5m.verdict({"e": row(1.0, 40.0, {"2019": 1.0, "2020": 1.0, "2021": 1.0,
                                             "2022": 1.0, "2023": 1.0,
                                             "2024": 0.0, "2025": -1.0})})["pass"] is False
    assert r5m.verdict({"e": row(-0.2, 60.0, {"2019": 1.0, "2020": 1.0, "2021": 1.0,
                                              "2022": 1.0, "2023": 1.0,
                                              "2024": 0.0, "2025": -1.0})})["pass"] is False
    assert r5m.verdict({"e": row(1.0, 60.0, {"2019": 1.0, "2020": 1.0, "2021": 1.0,
                                             "2022": -1.0, "2023": 1.0,
                                             "2024": 0.0, "2025": -1.0})})["pass"] is False


@needs_scores
def test_load_legs_footprint(r5m):
    """read-only: 12 легов, shape (20087,153), key 'G', ИДЕНТИЧНЫЕ маски."""
    info = r5m.load_legs()
    legs, mask = info["legs"], info["mask_common"]
    assert len(legs) == 12
    assert set(legs) == set(t for t, _c in r5m.POOL)
    for tag, L in legs.items():
        assert L["G"].shape == (r5m.N_SLOTS, r5m.N_NAMES)
        assert np.array_equal(np.isfinite(L["G"]), mask)   # общий OOF-регион
    assert int(mask.sum()) == 666_379
    # все маски совпадают — cover ансамбля = 666 379 без потерь
