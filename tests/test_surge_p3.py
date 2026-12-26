"""SURGE P3 — тесты канон-раннера sequence-моделей на df-c1 (PLAN-20261224v, P3,
пре-рег T-20261224-85 + AMEND-5; волна <= 12 тестов).

Исполняем функции ``scripts/diag/surge_p3_20261225.py`` (импорт через
``scripts.diag``, как канонический запуск раннера; модельный модуль
``surge_seq`` пишет параллельный агент — здесь используются собственные
детерминированные test-doubles ``_make_stub_api()``):
1. **SequenceBuilder** — каузальный own-history [N, L, C]: контекст строго
   предыдущие бары того же имени (no-lookahead), NaN при нехватке истории,
   канонический порядок (name, day, hour) и уникальность строк (assert);
2. **no-test-read** — ``day > VAL_END`` -> AssertionError в builder'е;
3. **D1** — ``p3_channel_columns``: канал не из group=base / отсутствует ->
   raise (не тихий 'other');
4. **by_year_ic/by_year_verdict** — годовые raw IC на синтетической панели
   (покрытие >= MIN_FOLD; ``not_covered`` при n_slots==0);
5. **robustness_grid** — 6 детерминированных конфигов; вердикт >= 5/6;
6. **ворота G1/G2** ``gate_verdict`` — логика IC и CI bootstrap;
7. **D2** — ``compare_runs_ok_p3`` ловит расхождение S/IC (fail_fast);
   ``_payload_p3`` стабилен (исключает gpu/rerun_failed/generated_utc/elapsed);
8. **stub-агрегаты** — ``_stub_aggregate_sequence`` NaN-safe [N, C*3];
9. **end-to-end run_p3** на синтетическом клоне (smoke) — полный протокол:
   вложенный отбор -> победитель, OOF {seq,xlstm,mamba,agg,n1}, IC-таблица,
   ворота, устойчивость; детерминизм ×2 (повторный вызов -> тот же победитель).

CPU-only, без сети/GPU; df-c1 не читается (синтетика в памяти/+scratch tmp).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from scripts.diag import surge_p3_20261225 as p3   # noqa: E402


# ---------------------------------------------------------------------------
# вспомогательные структуры (в пределах VAL_END 2025-04-23)
# ---------------------------------------------------------------------------

def _mini_index(ndays: int = 10, nhours: int = 3, nnames: int = 3,
                day0: str = "2024-01-02") -> pd.DataFrame:
    """index в каноническом (name, day, hour)-порядке, одна строка на (имя,
    day, hour), все дни <= VAL_END 2025-04-23."""
    days = pd.date_range(day0, periods=ndays, freq="D")
    rows = []
    for j in range(nnames):                 # (name, day, hour)-порядок
        for d in days:
            for h in range(nhours):
                rows.append({"name_col": int(j), "day": d, "hour": int(h)})
    return pd.DataFrame(rows)


def _flat_panel(n_slots: int, m_names: int, *, seed: int = 0):
    rng = np.random.default_rng(seed)
    ret24 = rng.normal(size=(n_slots, m_names)).astype(np.float64)
    S = rng.normal(size=(n_slots, m_names)).astype(np.float32)
    return ret24, S


# ---------------------------------------------------------------------------
# 1. SequenceBuilder: каузальность + PIT (lookahead-страж)
# ---------------------------------------------------------------------------

def test_seq_builder_causal_context_and_pit():
    idx = _mini_index(ndays=6, nhours=3, nnames=2)      # 36 строк, блока по 18
    n = len(idx)
    X = np.arange(n * 2, dtype=np.float32).reshape(n, 2)   # известные PIT-значения
    sb = p3.SequenceBuilder(idx, X, L=4, chunk=2)

    # контекст: для строки i глобальный row-id t-го предыдущего = i-1-t (тот же
    # блок имени), строго до i — каузальность (никакого самоссылки/вперёд)
    i = 9                                   # 11-я строка блока имени 0
    wi, valid = sb.context(np.array([i], dtype=np.int64))
    assert valid[0, :].sum() == 4           # 4 баров истории < L=4 (i-1..i-4 >= 0)
    assert list(wi[0]) == [8, 7, 6, 5]      # ровно предыдущие строки имени 0
    assert sb.block_start[9] == 0

    Seq = sb.build(np.array([i, 1, 3], dtype=np.int64))
    # строка 1: история = только бар 0 -> 1 валиден, L-1 строк NaN
    assert np.isfinite(Seq[1, 0, :]).all()
    assert np.isnan(Seq[1, 1:, :]).all()
    # строка 3: история = бары 2,1,0 -> первые 3 валидны, 4-я NaN
    assert np.isfinite(Seq[2, 0:3, :]).all()
    assert np.isnan(Seq[2, 3, :]).all()
    # значения = X предыдущих строк (PIT, жёстко)
    assert np.array_equal(Seq[0, 0, :], X[8])
    assert np.array_equal(Seq[0, 1, :], X[7])
    assert np.array_equal(Seq[0, 2, :], X[6])


def test_seq_builder_rejects_test_read():
    # день 2026-01-05 > VAL_END 2025-04-23 -> AssertionError (test читать нельзя)
    idx = pd.DataFrame({
        "name_col": np.array([0, 0], dtype=np.int64),
        "day": pd.to_datetime(["2025-04-22", "2026-01-05"]),
        "hour": np.array([10, 11], dtype=np.int64),
    })
    X = np.zeros((2, 2), dtype=np.float32)
    with pytest.raises(AssertionError, match="test читать запрещено"):
        p3.SequenceBuilder(idx, X, L=4)


def test_seq_builder_asserts_canonical_order_and_unique():
    # дубликат (имя, day, hour) -> raise
    idx = pd.DataFrame({
        "name_col": np.array([0, 0], dtype=np.int64),
        "day": pd.to_datetime(["2024-01-02", "2024-01-02"]),
        "hour": np.array([10, 10], dtype=np.int64),
    })
    with pytest.raises(AssertionError, match="дубли"):
        p3.SequenceBuilder(idx, np.zeros((2, 2), dtype=np.float32), L=4)
    # не-(name,day,hour)-порядок -> raise
    idx2 = pd.DataFrame({
        "name_col": np.array([1, 0], dtype=np.int64),
        "day": pd.to_datetime(["2024-01-03", "2024-01-02"]),
        "hour": np.array([10, 11], dtype=np.int64),
    })
    with pytest.raises(AssertionError, match="не каноничен"):
        p3.SequenceBuilder(idx2, np.zeros((2, 2), dtype=np.float32), L=4)


# ---------------------------------------------------------------------------
# 2. D1: канал не из group=base -> raise (не тихий 'other')
# ---------------------------------------------------------------------------

def _base_group(feature_names):
    return {c: "base" for c in feature_names}


def test_p3_channel_columns_d1_guard():
    fn = list(p3.SEQ_CHANNELS)
    grp = _base_group(fn)
    idx = p3.p3_channel_columns(fn, grp)
    assert len(idx) == p3.C_SEQ and len(set(idx)) == p3.C_SEQ
    # порядок = SEQ_CHANNELS
    for c, i in zip(p3.SEQ_CHANNELS, idx):
        assert fn[i] == c
    # канал переведён в другую группу -> raise (AMEND-5: каналы = base)
    grp2 = dict(grp)
    grp2["rv_1m"] = "cal"
    with pytest.raises(AssertionError, match="base"):
        p3.p3_channel_columns(fn, grp2)
    # отсутствующий канал -> raise
    with pytest.raises(AssertionError, match="feature_names"):
        p3.p3_channel_columns(fn[:-1], _base_group(fn[:-1]))
    # колонка без группы в целом -> raise (D1, ADR-0053)
    fn2 = ["ret_1h", "anon_no_group"]
    grp_no = {"ret_1h": "base"}                     # anon_no_group без группы
    with pytest.raises(AssertionError):
        p3.p3_channel_columns(fn2, grp_no)


# ---------------------------------------------------------------------------
# 3. by_year_ic / by_year_verdict (raw IC, покрытие >= MIN_FOLD)
# ---------------------------------------------------------------------------

def test_by_year_ic_and_verdict():
    n_slots, m_names = 80, 24           # m_names >= MIN_NAMES=20; >= MIN_YEAR_SLOTS=20
    # S == ret24 -> перслот-IC = 1.0 (детерминированный позитив)
    ret24 = np.linspace(-1, 1, m_names)[None, :].repeat(n_slots, axis=0) \
        + np.random.default_rng(0).normal(0, 1e-6, size=(n_slots, m_names))
    S = ret24.astype(np.float32)
    slot_year = np.array([2020] * 20 + [2021] * 20 + [2022] * 20
                         + [2024] * 20, dtype=np.int64)
    # fold: 2020->fold2, 2021->fold2, 2022->fold4, 2024->fold7 (все >= 2)
    slot_fold = np.concatenate([
        np.full(20, 2), np.full(20, 2), np.full(20, 4), np.full(20, 7)])
    by = p3.by_year_ic(S, ret24, slot_year, slot_fold, min_fold=2)
    # покрытые годы измеримы и дают IC > 0 (perfect predictor)
    for y in (2020, 2021, 2022, 2024):
        assert by[y]["n_slots"] == 20
        assert by[y]["ic"] == pytest.approx(1.0, abs=0.05)
    # год без слотов в покрытии -> not_covered (без IC)
    for y in (2019, 2023, 2025):
        assert by[y]["n_slots"] == 0 and by[y]["ic"] is None
    v = p3.by_year_verdict(by)
    assert v["present_years"] == [2020, 2021, 2022, 2024]
    assert v["not_covered"] == [2019, 2023, 2025]
    assert v["all_present_positive"] is True and v["pass"] is True
    assert v["sparse_years"] == []


def test_by_year_ic_drops_noncovered_slots():
    # слоты фолда < min_fold отбрасываются из года (даже если год есть)
    n_slots, m_names = 30, 24
    ret24 = np.random.default_rng(1).normal(size=(n_slots, m_names))
    S = ret24.astype(np.float32)
    slot_year = np.full(n_slots, 2020, dtype=np.int64)
    slot_fold = np.concatenate([np.full(20, 1), np.full(10, 2)])   # 20 слотов fold1
    by = p3.by_year_ic(S, ret24, slot_year, slot_fold, min_fold=2)
    assert by[2020]["n_slots"] == 10        # учтены только слоты fold >= 2
    assert by[2020]["ic"] == pytest.approx(1.0, abs=0.05)


# ---------------------------------------------------------------------------
# 4. robustness_grid: 6 конфигов + вердикт >= 5/6
# ---------------------------------------------------------------------------

def test_robustness_grid_configs_and_verdict():
    hp = {"n_epochs": 4, "lr": 3e-4, "dropout": 0.0}
    cfgs = p3.robustness_grid_configs(hp)
    assert len(cfgs) == p3.ROBUST_N_CONFIGS == 6
    assert [c["name"] for c in cfgs] == [
        "base", "seed_1", "seed_2", "seed_3", "epochs_up", "lr_mult"]
    # все конфиги различимы (hp- или seeds-вариация) и детерминированы
    keys = [(tuple(sorted(c["hp"].items())), c["seeds"]) for c in cfgs]
    assert len(set(keys)) == 6
    assert cfgs[4]["hp"]["n_epochs"] == 5            # epochs_up: +1
    assert cfgs[5]["hp"]["lr"] == pytest.approx(4.5e-4)   # lr_mult: *1.5
    # вердикт: >= 5/6 -> pass (ровно 5 из 6 выше порога)
    ics = {"base": 0.136, "seed_1": 0.136, "seed_2": 0.137, "seed_3": 0.136,
           "epochs_up": 0.140, "lr_mult": 0.132}
    v = p3.robustness_verdict(ics, threshold=0.135, pass_n=5)
    assert v["n_pass"] == 5 and v["rob_g2_pass"] is True
    # 3/6 -> fail
    v2 = p3.robustness_verdict(
        {k: (0.14 if i < 3 else 0.12) for i, k in enumerate(ics)},
        threshold=0.135, pass_n=5)
    assert v2["n_pass"] == 3 and v2["rob_g2_pass"] is False


# ---------------------------------------------------------------------------
# 5. ворота G1/G2 (primary = S_seq; gate_verdict — общий с P2)
# ---------------------------------------------------------------------------

def test_gate_verdict_g1_g2_logic():
    boot = {"delta_ic": 0.02, "ci_lo": 0.008, "ci_hi": 0.033}
    v = p3.gate_verdict(p3.G2_GATE + 0.005, boot,
                        g1=p3.G1_GATE, g2=p3.G2_GATE)
    assert v["g1"] is True and v["g2"] is True
    v = p3.gate_verdict(p3.G1_GATE - 0.005, boot,
                        g1=p3.G1_GATE, g2=p3.G2_GATE)
    assert v["g1"] is False and v["g2"] is False
    boot_inc = {"delta_ic": 0.004, "ci_lo": -0.010, "ci_hi": 0.018}
    v = p3.gate_verdict(p3.G2_GATE + 0.001, boot_inc,
                        g1=p3.G1_GATE, g2=p3.G2_GATE)
    assert v["g1"] is True and v["g2"] is False
    assert v["ci_excludes_zero"] is False
    v = p3.gate_verdict(0.1200, boot, g1=p3.G1_GATE, g2=p3.G2_GATE)
    assert v["g1"] is True and v["g2"] is False


# ---------------------------------------------------------------------------
# 6. D2 (ADR-0053): compare_runs_ok_p3 + payload-стабильность
# ---------------------------------------------------------------------------

def _write_other(stem: Path, Ss: dict, ic_table: dict) -> None:
    np.savez(stem.parent / f"{stem.name}.S.npz", **Ss)
    (stem.parent / f"{stem.name}.json").write_text(
        json.dumps({"ic_table": ic_table, "payload_sha256": "abc"}),
        encoding="utf-8")


def test_compare_runs_ok_p3_detects_mismatch(tmp_path):
    rng = np.random.default_rng(0)
    n_slots, m_names = 8, 4
    Ss = {c: rng.normal(size=(n_slots, m_names)).astype(np.float32)
          for c in ("seq", "xlstm", "mamba", "agg", "n1")}
    ic_table = {c: {"ic": round(float(0.12 + 0.01 * i), 4)}
                for i, c in enumerate(Ss)}
    stem = Path(tmp_path) / "other"
    _write_other(stem, Ss, ic_table)

    # канон: S побайтово == other, IC совпадают -> ok
    r = p3.compare_runs_ok_p3(Ss, stem, ic_table)
    assert r["ok"] is True and r["compare"]["fail_fast"] is False

    # порча IC -> fail_fast (ic_ok False, S не тронуты)
    ic_bad = {k: {"ic": round(v["ic"] + 0.5, 4)} for k, v in ic_table.items()}
    r = p3.compare_runs_ok_p3(Ss, stem, ic_bad)
    assert r["ok"] is False and r["compare"]["fail_fast"] is True
    assert r["compare"]["ic_ok"] is False and r["compare"]["s_ok"] is True

    # порча S (материальное расхождение > S_TOL) -> s_ok False
    Ss_bad = {k: v.copy() for k, v in Ss.items()}
    Ss_bad["seq"][0, 0] += 0.5
    r = p3.compare_runs_ok_p3(Ss_bad, stem, ic_table)
    assert r["compare"]["s_ok"] is False and r["ok"] is False


def test_payload_p3_stable_and_write_reports(tmp_path):
    report = {
        "ic_table": {"seq": {"ic": 0.1347}, "agg": {"ic": 0.1100}},
        "gpu": {"vram_used_mb": 123}, "rerun_failed": True,
        "generated_utc": "2026-12-25T00:00:00+00:00", "elapsed_s": 1.0,
        "fit_time_s": {"seq": 1.0}, "run": {"run_id": "r", "git_sha": "s",
                                            "fit_time_s": 1},
    }
    p1, sha1 = p3._payload_p3(report)
    sha2 = p3._payload_p3(dict(report))[1]
    assert sha1 == sha2
    for k in ("gpu", "rerun_failed", "generated_utc", "elapsed_s",
              "fit_time_s"):
        assert k not in p1
    assert "ic_table" in p1 and "gpu" not in p1

    # write_reports_p3: три файла, payload_sha256 записан в отчёт
    stem = Path(tmp_path) / "run-p3"
    p3.write_reports_p3(report, stem)
    assert report["payload_sha256"] == sha1
    assert (stem.parent / f"{stem.name}.json").exists()
    assert (stem.parent / f"{stem.name}.payload.json").exists()
    assert (stem.parent / f"{stem.name}.run.json").exists()
    # payload.json содержит ровно canonical payload -> его SHA == sha1
    payload = json.loads((stem.parent / f"{stem.name}.payload.json").read_text(
        encoding="utf-8"))
    assert payload["ic_table"] == report["ic_table"]
    import hashlib
    re_sha = hashlib.sha256(
        json.dumps(payload, sort_keys=True, ensure_ascii=False)
        .encode("utf-8")).hexdigest()
    assert re_sha == sha1


# ---------------------------------------------------------------------------
# 7. stub-агрегаты: NaN-safe mean/std/skew [N, C*3]
# ---------------------------------------------------------------------------

def test_stub_aggregate_sequence_nan_safe():
    rng = np.random.default_rng(3)
    Seq = rng.normal(size=(5, 12, 2)).astype(np.float32)
    Seq[0, :, 0] = np.nan                       # канал 0 строка 0 полностью NaN
    Agg = p3._stub_aggregate_sequence(Seq)
    assert Agg.shape == (5, 6)                  # [N, C*3] = [5, 2*3]
    # строка/канал без финитных точек -> mean/std/skew = 0 (NaN не протекает)
    assert not np.isnan(Agg[0, 0]) and float(Agg[0, 0]) == 0.0
    assert not np.isnan(Agg[0, 1]) and float(Agg[0, 1]) == 0.0
    # строка с данными -> mean/std конечны и > 0 (std ненулевой)
    assert np.isfinite(Agg[1, 0]) and np.isfinite(Agg[1, 1])
    assert float(Agg[1, 1]) > 1e-6


# ---------------------------------------------------------------------------
# 8. end-to-end run_p3 на синтетике (smoke-протокол AMEND-5) + детерминизм ×2
# ---------------------------------------------------------------------------

def test_run_p3_endtoend_synthetic(tmp_path):
    ds = Path(tmp_path) / "df-c1-synth-p3-e2e"
    p3.make_synthetic_clone_p3(ds, n_names=24, n_days=384)
    data = p3.load_dataset(ds)
    assert data["ds"] == ds.name
    api = p3._make_stub_api()

    res = p3.run_p3(data, api=api, device="cpu", smoke=True)
    S = res["S"]
    assert set(S) == {"seq", "xlstm", "mamba", "agg", "n1"}
    for k in S:
        assert S[k].shape == (data["n_slots"], data["m_names"])
    # seq/xlstm/mamba/agg покрывают значимый кусок панели (фолды >= 2)
    for k in ("seq", "xlstm", "mamba", "agg"):
        assert np.isfinite(S[k]).sum() > 0
    # синтетический n1 — из S_agg: та же OOF-область (fold 0 warm-up вне OOF)
    assert (np.isfinite(S["n1"]).sum()
            == np.isfinite(S["agg"]).sum())
    # nested-отбор: победитель и hp заморожены
    assert res["nested"]["winner"] in ("xlstm", "mamba")
    assert float(res["nested"]["inner_ic_xlstm"]) >= 0.0
    assert float(res["nested"]["inner_ic_mamba"]) >= 0.0
    # IC-таблица: все ключи, числовые IC
    for k in ("seq", "xlstm", "mamba", "agg", "n1"):
        assert k in res["ic_table"]
        assert np.isfinite(float(res["ic_table"][k]["ic"]))
        assert int(res["ic_table"][k]["n_finite_S"]) > 0
    # ворота: структура (G1/G2 — booleans; seq_vs_n1-бутстрап присутствует)
    gv = res["gates"]["verdict"]
    assert set(gv) >= {"g1", "g2", "g2_ic_ok", "ci_excludes_zero"}
    assert isinstance(gv["g1"], bool) and isinstance(gv["g2"], bool)
    assert res["gates"]["seq_vs_n1"]["n_folds_used"] == 6   # фолды 2..7
    # устойчивость: сетка из 6 конфигов + годовой разрез
    assert res["robustness"]["grid"]["total"] == 6
    assert res["robustness"]["grid"]["n_pass"] <= 6
    assert len(res["robustness"]["by_year"]["per_year"]) == len(p3.YEARS)
    # отчётные ΔIC (не ворота): seq−agg, xlstm−mamba
    assert set(res["deltas"]) == {"seq_vs_agg", "xlstm_vs_mamba"}

    # детерминизм ×2: тот же победитель и те же ключевые IC
    res2 = p3.run_p3(data, api=api, device="cpu", smoke=True)
    assert res2["nested"]["winner"] == res["nested"]["winner"]
    assert res2["nested"]["hp_winner"] == res["nested"]["hp_winner"]
    for k in ("seq", "xlstm", "mamba", "agg"):
        assert res2["ic_table"][k]["ic"] == res["ic_table"][k]["ic"]
