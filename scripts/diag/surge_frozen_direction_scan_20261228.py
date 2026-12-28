"""T-20261228-108 (Stage A) — скан направленности ВСЕХ frozen P2-скоров мерой T-106
(OOF/val; НЕ кандидат, НЕ test; до решения «новое обучение стороны»).

Вопрос: есть ли среди уже обученных frozen P2-скоров вход, направленнее gbdt70
(+70.5 бп, кандидат-3 FAIL — валовый потолок книги ≈2.6 %/мес), который
каноническая батарея никогда не тестировала? Если да — готовый кандидат-4 без
нового обучения; если нет — Stage B (новое обучение стороны, пре-рег T-109).

Мера и маски ИДЕНТИЧНЫ T-20261228-106 (байт-совместимость; sanity: gbdt70 top@8
должен воспроизвести +70.5, CI 37.8..103.3). CPU, GPU 0, frozen не меняется,
test не читается.

Запуск:
  .\\scripts\\run.ps1 scripts\\diag\\surge_frozen_direction_scan_20261228.py \\
      --out reports\\surge-frozen-direction-scan-20261228     # canon
  (повтор с ...-rerun — канон==RERUN payload)
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
for _p in ("src", "scripts", "scripts/diag"):
    sys.path.insert(0, str(ROOT / _p))

import surge_d0_20261224 as s0                              # noqa: E402
import surge_cand2_accept_20261228 as b                    # noqa: E402
import surge_cand2_direction_diag_20261228 as t106          # noqa: E402

NPZ = ROOT / "reports/surge-p2-20261225-real-b.S.npz"
CHAIN_NPZ = ROOT / "reports/surge-cand2-chain-20261228.S.npz"
SCORES = ("gbdt70", "mlp70", "gbdt62", "m0b70", "stack70", "n1")
KS = (4, 5, 8)
K_CI = 8
B_BOOT = 2000
SEED = 20261228
# Внешний якорь — T-20261228-106 (AMEND-2, payload 226485b6): gbdt70 ПОД chain-coverage
# маской (cov=isfinite(G_cand2) & M_BOTH, val/hidx>train_end). Per-score own-coverage —
# оперативная мера скана; chain-cov строка — только sanity механики.
T106_EXPECTED = dict(
    top8=70.5, ci_lo=37.8, ci_hi=103.3, bot8=-86.6, train8=68.9, val_all=-26.65)
TOL = 0.6                                                   # бп — допуск sanity (±round/boot)


def _make_g_holder() -> pathlib.Path:
    """Временный npz с key ``G`` (shape 20087x153) — _shared строит маски M_BOTH/
    hidx/train_end (они НЕ зависят от значений G; G-холдер нужен лишь load_score).
    Значение G = frozen gbdt70 (совпадает с масками, которые строил бы реальный скор)."""
    tmp_dir = ROOT / ".tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    holder = tmp_dir / "frozen-scan-shape-G.npz"
    src = np.load(NPZ)
    np.savez(holder, G=np.asarray(src["gbdt70"], dtype=np.float64))
    return holder


def _t106_chain_sanity(gbdt70: np.ndarray, ret: np.ndarray, sh: dict) -> dict:
    """Воспроизводит РОВНО строку gbdt70 диагностики T-106 (payload 226485b6): маска =
    isfinite(G_cand2) & M_BOTH (chain-coverage), val/hidx>train_end. Внешний валидатор
    механики: top@8=+70.5, CI 37.8..103.3, bot@8=-86.6, train@8=+68.9, val_all=-26.65."""
    gc = np.asarray(np.load(CHAIN_NPZ)["G"], dtype=np.float64)
    cov = np.isfinite(gc)
    row_val = np.greater(sh["hidx_dt"], np.datetime64(sh["train_end"]))[:, None]
    msk = cov & sh["M_BOTH"][:, None]
    val_mask = msk & row_val
    train_mask = msk & ~row_val
    top, raw, nt = t106.das8(gbdt70, ret, val_mask, K_CI, "top")
    bot, raw_b, nb = t106.das8(gbdt70, ret, val_mask, K_CI, "bot")
    ci = t106.boot_ci_cent(gbdt70, ret, val_mask, K_CI, SEED)
    train, _, ntr = t106.das8(gbdt70, ret, train_mask, K_CI, "top")
    val_all = round(float(np.nanmean(ret[val_mask])) * 1e4, 2)
    exp = T106_EXPECTED
    passed = bool(
        top is not None and abs(top - exp["top8"]) <= TOL
        and ci[0] is not None and abs(ci[0] - exp["ci_lo"]) <= TOL
        and abs(ci[1] - exp["ci_hi"]) <= TOL
        and bot is not None and abs(bot - exp["bot8"]) <= TOL
        and train is not None and abs(train - exp["train8"]) <= TOL
        and abs(val_all - exp["val_all"]) <= 0.06)
    return dict(got=dict(top8=top, ci_lo=ci[0], ci_hi=ci[1], bot8=bot, train8=train,
                         val_all=val_all, mask="chain-coverage (T-106)"),
                expected=exp, passed=passed)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=str(ROOT / "reports/surge-frozen-direction-scan-20261228"))
    a = ap.parse_args(argv)

    holder = _make_g_holder()
    b._SCORE_PATH = str(holder)
    b._FIXTURE = None
    b._shared.cache_clear()
    sh = b._shared()

    src = np.load(NPZ)
    data = {k: np.asarray(src[k], dtype=np.float64) for k in SCORES}
    ret = t106.load_targets_h8()
    row_val = np.greater(sh["hidx_dt"], np.datetime64(sh["train_end"]))[:, None]

    t0 = time.time()
    rows = []
    for name in SCORES:
        s = data[name]
        cov = np.isfinite(s)
        msk = cov & sh["M_BOTH"][:, None]
        val_mask = msk & row_val
        train_mask = msk & ~row_val
        val_all = round(float(np.nanmean(ret[val_mask])) * 1e4, 2) if val_mask.any() else None
        for k in KS:
            dt, raw, nt = t106.das8(s, ret, val_mask, k, "top")
            db, raw_b, nb = t106.das8(s, ret, val_mask, k, "bot")
            ci = t106.boot_ci_cent(s, ret, val_mask, K_CI, SEED) if k == K_CI else (None, None)
            rows.append(dict(score=name, k=int(k), d8_cent=dt, d8_raw=raw, n_top=int(nt),
                             d8bot_cent=db, d8bot_raw=raw_b, n_bot=int(nb),
                             ci_lo=ci[0], ci_hi=ci[1], val_all_mean_bp=val_all,
                             n_val_cells=int(val_mask.sum())))
        gt, _, gtn = t106.das8(s, ret, train_mask, 8, "top")
        rows.append(dict(score=f"{name} (train, справка)", k=8, d8_cent=gt, d8_raw=None,
                         n_top=int(gtn), d8bot_cent=None, d8bot_raw=None, n_bot=0,
                         ci_lo=None, ci_hi=None, val_all_mean_bp=None,
                         n_val_cells=int(train_mask.sum())))

    sanity = _t106_chain_sanity(data["gbdt70"], ret, sh)
    report = {
        "kind": "T-20261228-108 (Stage A) frozen P2 score direction scan (NOT candidate, NOT test)",
        "score_npz": str(NPZ),
        "val_seg": f"[{sh['first_val_day']}, {s0.VAL_END}]",
        "mask_operative": "isfinite(score-own) & M_BOTH & val (per-score own coverage)",
        "sanity_mask": "chain-coverage (isfinite(G_cand2) & M_BOTH & val) — байт-комп. T-106 226485b6",
        "seed": SEED, "B_boot": B_BOOT,
        "measure": "de-centered D@8 (mean(top-k)-mean(all|slot)) per T-106; raw=справка (бета рынка)",
        "sanity_t106_chain": sanity,
        "sanity_passed": bool(sanity["passed"]),
        "rows": rows,
        "elapsed_s": round(time.time() - t0, 1),
    }
    if not sanity["passed"]:
        report["scan_verdict"] = ("FAIL (sanity gbdt70-под-chain-cov != T-106: "
                                  f"{sanity['got']}) — механика скана сломана")
    else:
        cand = [r for r in rows if r["score"] in _non_anchor(SCORES)
                and r["k"] == K_CI and r["d8_cent"] is not None
                and r["ci_lo"] is not None and r["ci_lo"] > 0
                and r["d8_cent"] >= 80.0 and r["d8bot_cent"] is not None
                and r["d8bot_cent"] <= 0.0]
        report["scan_verdict"] = ("Case SHOT: " + ", ".join(sorted({r['score'] for r in cand}))
                                  if cand else "Case KEEP: gbdt70 остаётся самым направленным frozen-скором -> Stage B (пре-рег T-109)")

    report["payload_sha256"] = t106.payload_sha({k: v for k, v in report.items()
                                                 if k not in ("elapsed_s", "payload_sha256")})
    out = pathlib.Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".json").write_text(json.dumps(report, ensure_ascii=False, indent=1, default=str),
                                        encoding="utf-8")
    out.with_suffix(".payload.json").write_text(
        json.dumps({k: v for k, v in report.items() if k != "rows"},
                   ensure_ascii=False, indent=1, default=str), encoding="utf-8")

    md = ["# T-20261228-108 (Stage A) — скан направленности frozen P2-скоров (val), мера T-106",
          f"payload_sha `{report['payload_sha256'][:8]}…` | val [{report['val_seg']}] | "
          f"мера/маски — T-106 (sanity-маска: chain-cov) | seed {SEED} | B {B_BOOT}",
          "",
          f"**Sanity (gbdt70 под chain-cov, байт-комп. T-106 226485b6):** "
          f"got={sanity['got']} expected={sanity['expected']} passed={sanity['passed']}",
          "",
          f"**Вердикт скана:** {report['scan_verdict']}",
          "",
          "| score | k | D@8 cent (бп) | D@8 raw (бп) | D@8bot cent | CI(top−all) (бп) | n | val cells | val mean(all) (бп) |",
          "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r['score']} | {r['k']} | {r['d8_cent']} | {r['d8_raw']} | {r['d8bot_cent']} | "
                  f"{r['ci_lo']}…{r['ci_hi']} | {r['n_top']} | {r['n_val_cells']} | {r['val_all_mean_bp']} |")
    md.append("")
    md.append("Оперативная мера — per-score own-coverage (что батарея видит как вход); sanity-строка "
              "gbdt70 — под chain-coverage маской T-106 (внешний якорь, байт-комп.). Критерии "
              "(пре-рег T-108): SHOT — ∃ скор≠gbdt70 с D@8(top,k=8)≥+80, CI∌0, D@8bot(k=8)≤0 → "
              "кандидат-4 (T-110, без нового обучения); иначе KEEP → Stage B (новое обучение стороны, "
              "пре-рег T-109). Мера де-центрированная; raw — справочно.")
    out.with_suffix(".md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(json.dumps({"payload_sha256": report["payload_sha256"], "sanity_passed": sanity.get("passed"),
                      "verdict": report["scan_verdict"], "rows_n": len(rows),
                      "elapsed_s": report["elapsed_s"]}, ensure_ascii=False))
    return 0


def _non_anchor(scores):
    return [s for s in scores if s != "gbdt70"]


if __name__ == "__main__":
    raise SystemExit(main())
