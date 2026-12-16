r"""E2 — Stage A panel-pretrain (PanelSetEncoder) + M2 flow-pretrain (PLAN-20261215k §2.3/§5, T-20261215-45).

Runs the E2 protocol on the **train-only** xsec panel plus the frozen sf_ds2 /
M2 stores:

1. **Stage A** (5 seeds {7,11,15,19,23}): ``PanelSetEncoder`` on panel train
   days (2 masked self-attention blocks over the day's names, per-day ListNet
   on rank-gauss(fwd_ret_5) + fwd_ret_21 multi-task + 15 % masked-feature
   reconstruction; AdamW lr 3e-4 wd 1e-2, 30 epochs, batch 8 days, AMP bf16,
   deterministic).  Test panel rows are never loaded/read.
2. **Panel-val IC (report)**: within-day Spearman (head-5 score and the
   linear-readout score) vs fwd_ret_5 on the val panel (95 593 rows).
3. **Transfer SK (gate > 0.03)**: sf_ds2 events (train-only) matched PIT to
   emb_panel[secid, d_ex] (nearest previous panel-train day, fail-closed);
   deterministic linear readout = ridge([emb 32, day_ctx 8] ->
   per-day rank-gauss(fwd_ret_5)) fitted on panel train only (never on events),
   score zfam-normalised -> ``ef_metrics.sk_stats`` (SK + month-block CI95 +
   placebo).  BK (book vs blind) reported.
4. **M2-предобучение**: ``M2FlowEncoder`` on M2 train (61 151, поток → реверс,
   bounded direction target); M2 val skill reported.  Its representation feeds
   the event readout; ablation «без M2» = the same readout without the flow
   features -> Δ transfer SK on the M2-covered subset (same fit/apply rows).
5. **Детерминизм ×2**: ``--rerun`` recomputes the identical pipeline and writes
   ``reports/ef-e2-20261216-rerun.{json,md}``, verifying ``payload_sha256`` equals
   the canon byte-for-byte (only ``generated_utc`` and timing/GPU-log fields are
   outside the hash; the embedding witness sha is inside it).

E2 gate: transfer SK (ensemble, no-M2 readout) > 0.03 — otherwise an honest
kill of the Stage A branch (PLAN §7).  GPU-only (RULES §6); no silent CPU
fallback.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from nn_robot.models import ef_panel as ep                    # noqa: E402
from nn_robot.signal import ef_metrics as m                   # noqa: E402

PANEL = ROOT / "data/reference/xsec_panel/RUN-20261208-xsec1/panel.parquet"
SF_DS2 = ROOT / "data/processed/sf_ds2/RUN-20261216-182959-sfds2/sf_ds2.parquet"
M2EV = ROOT / "data/processed/ff_f6/RUN-20261211-165442-d665eef/m2_events.parquet"
OUT_J = ROOT / "reports" / "ef-e2-20261216.json"
OUT_MD = ROOT / "reports" / "ef-e2-20261216.md"
OUT_J_RERUN = ROOT / "reports" / "ef-e2-20261216-rerun.json"
OUT_MD_RERUN = ROOT / "reports" / "ef-e2-20261216-rerun.md"

TRANSFER_GATE = 0.03
RIDGE_ALPHA = 1.0
SMOKE_BOOT = 40
SMOKE_PLACEBO = 20
M2_FLOW_CAP = 2.0            # direction target denom: tanh(R * (1/M2_FLOW_CAP))

HASH_EXCLUDE = ("generated_utc", "elapsed_s", "stage_elapsed_s",
                "gpu_start", "gpu_end", "rerun")


# ---------------------------------------------------------------------------
def git_sha() -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT,
                             capture_output=True, text=True, check=True)
        return out.stdout.strip()[:12]
    except Exception:  # noqa: BLE001
        return "unknown"


def nvidia_smi() -> dict:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,memory.used,utilization.gpu",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, check=True)
        parts = [p.strip() for p in out.stdout.split(",")]
        return {"line": out.stdout.strip(),
                "name": str(parts[0]) if len(parts) else "",
                "mem_total_mb": float(parts[1]) if len(parts) > 1 else None,
                "mem_used_mb": float(parts[2]) if len(parts) > 2 else None,
                "util_pct": float(parts[3]) if len(parts) > 3 else None}
    except Exception:  # noqa: BLE001
        return {"line": "nvidia-smi unavailable"}


def _sha(x: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


# ---------------------------------------------------------------------------
# panel features (train+val only; test rows never read)
# ---------------------------------------------------------------------------
def build_panel_features(panel: pd.DataFrame) -> pd.DataFrame:
    df = panel[panel["segment"].isin(["train", "val"])].copy()
    df = df.sort_values(["secid", "day"]).reset_index(drop=True)
    close = df["close"].astype(float)
    grp = df.groupby("secid", sort=True)
    df["ret_1"] = close / grp["close"].shift(1) - 1.0
    df["ret_5"] = close / grp["close"].shift(5) - 1.0
    df["ret_21"] = close / grp["close"].shift(21) - 1.0
    df["vol20"] = grp["ret_1"].transform(lambda s: s.rolling(20, min_periods=5).std())
    df["range"] = (df["high"].astype(float) - df["low"].astype(float)) / close
    df["log_value"] = np.log(df["value"].astype(float) + 1.0)
    df["log_volume"] = np.log(df["volume"].astype(float) + 1.0)
    df["log_age"] = np.log(df["age_days"].astype(float) + 1.0)
    df["liquid20"] = df["liquid20"].astype(float)

    dg = df.groupby("day", sort=True)
    df["mkt_ret"] = dg["ret_1"].transform(lambda s: s.mean())
    df["mkt_vol"] = dg["ret_1"].transform(lambda s: s.std())
    df["mkt_range"] = dg["range"].transform(lambda s: s.mean())
    df["mkt_log_value"] = dg["log_value"].transform(lambda s: s.mean())
    df["mkt_log_n"] = dg["log_value"].transform(lambda s: float(np.log(len(s))))
    df["mkt_ret_5"] = dg["ret_5"].transform(lambda s: s.mean())
    df["mkt_ret_21"] = dg["ret_21"].transform(lambda s: s.mean())
    df["mkt_vol20"] = dg["vol20"].transform(lambda s: s.mean())
    df["xret_1"] = df["ret_1"] - df["mkt_ret"]
    df["xret_5"] = df["ret_5"] - df["mkt_ret_5"]
    df["xret_21"] = df["ret_21"] - df["mkt_ret_21"]
    return df


def standardize_cols(X: np.ndarray, train_mask: np.ndarray) -> tuple[np.ndarray, list[dict]]:
    xs = np.empty_like(X, dtype=np.float64)
    stats: list[dict] = []
    tr = X[train_mask]
    for j in range(X.shape[1]):
        v = tr[:, j]
        mu = float(np.nanmean(v))
        sd = float(np.nanstd(v))
        if not np.isfinite(sd) or sd <= 1e-12:
            sd = 1.0
        col_x = (X[:, j] - mu) / sd
        xs[:, j] = np.where(np.isfinite(col_x), np.clip(col_x, -5.0, 5.0), 0.0)
        stats.append({"mean": round(float(mu), 6), "std": round(float(sd), 6)})
    return xs, stats


def build_train_val(panel: pd.DataFrame):
    feat = build_panel_features(panel)
    feat = feat[~feat["excluded"].astype(bool)].reset_index(drop=True)
    train = feat[feat["segment"] == "train"].reset_index(drop=True)
    val = feat[feat["segment"] == "val"].reset_index(drop=True)

    tr_mask = (feat["segment"] == "train").to_numpy()
    Xf, feat_stats = standardize_cols(feat[list(ep.PANEL_FEATURES)].to_numpy(float), tr_mask)

    ctx_df = feat.drop_duplicates("day").reset_index(drop=True)
    ctx_tr_ = (ctx_df["segment"] == "train").to_numpy()
    Xc, ctx_stats = standardize_cols(ctx_df[list(ep.DAY_CTX_FEATURES)].to_numpy(float), ctx_tr_)
    day_ctx_map = {d: v for d, v in zip(ctx_df["day"], Xc)}

    secid_universe = sorted(set(feat["secid"].unique()))
    secid2i = {s: i for i, s in enumerate(secid_universe)}

    def mk(d):
        days = []
        for day, g in d.groupby("day", sort=True):
            g = g.sort_values("secid")
            fi = g.index.to_numpy()
            f5 = g["fwd_ret_5"].to_numpy(float)
            f21 = g["fwd_ret_21"].to_numpy(float)
            days.append({
                "day": day,
                "feat": np.ascontiguousarray(Xf[fi].astype(np.float32)),
                "secid": g["secid"].map(secid2i).to_numpy(np.int64).copy(),
                "day_ctx": np.ascontiguousarray(day_ctx_map[day].astype(np.float64)),
                "t5": ep.rank_gauss(f5).astype(np.float32),
                "v5": np.isfinite(f5),
                "t21": ep.rank_gauss(f21).astype(np.float32),
                "v21": np.isfinite(f21),
                "fwd5": f5,
                "secid_str": g["secid"].to_numpy(dtype=object),
            })
        return days

    return (mk(train), mk(val), len(secid_universe), feat_stats, ctx_stats,
            secid_universe, secid2i, feat)


def concat_rows(days, field):
    if field == "feat":
        return np.concatenate([d["feat"] for d in days]).astype(np.float64)
    if field in ("ctx", "day_ctx"):
        raise KeyError("use 'ctx_row' — ctx must be broadcast per-row")
    if field == "ctx_row":
        return np.concatenate([np.repeat(d["day_ctx"][None, :], len(d["secid_str"]), axis=0)
                               for d in days]).astype(np.float64)
    if field == "t5":
        return np.concatenate([d["t5"] for d in days]).astype(np.float64)
    if field == "fwd5":
        return np.concatenate([d["fwd5"] for d in days]).astype(np.float64)
    if field == "secid_str":
        return np.concatenate([d["secid_str"] for d in days], dtype=object)
    if field == "day":
        return np.concatenate([[d["day"]] * len(d["secid_str"]) for d in days])
    raise KeyError(field)


def encode_emb(model, days, device):
    return np.concatenate([e.astype(np.float32)
                           for e in ep.encode_panel_days(model, days, device=device)])


def score_head5(model, days, device):
    model.eval()
    dev = next(model.parameters()).device
    out = []
    bsz = 8
    with torch.no_grad():
        for b0 in range(0, len(days), bsz):
            batch = days[b0:b0 + bsz]
            Bp = len(batch)
            Nm = max(len(d["feat"]) for d in batch)
            feat = torch.zeros(Bp, Nm, ep.N_FEAT, device=dev, dtype=torch.float32)
            secid = torch.zeros(Bp, Nm, dtype=torch.long, device=dev)
            cotx = torch.zeros(Bp, ep.N_CTX, device=dev, dtype=torch.float32)
            mask = torch.zeros(Bp, Nm, dtype=torch.bool, device=dev)
            offs = []
            for j, d in enumerate(batch):
                n = len(d["feat"])
                feat[j, :n] = torch.as_tensor(d["feat"], device=dev)
                secid[j, :n] = torch.as_tensor(d["secid"], device=dev)
                cotx[j] = torch.as_tensor(d["day_ctx"], device=dev)
                mask[j, :n] = True
                offs.append(n)
            with torch.autocast("cuda", dtype=torch.bfloat16) if dev.type == "cuda" \
                    else torch.autocast("cpu", enabled=False):
                res = model(feat, secid, cotx, mask)
            sc = res["score5"].float().cpu().numpy()
            for j, n in enumerate(offs):
                out.append(np.ascontiguousarray(sc[j, :n]))
    return np.concatenate(out)


def ridge_fit(X, y, alpha=RIDGE_ALPHA):
    ok = np.isfinite(y) & np.all(np.isfinite(X), axis=1)
    Xe = np.column_stack([np.ones(int(ok.sum())), X[ok]])
    Ye = y[ok]
    A = Xe.T @ Xe + alpha * np.eye(Xe.shape[1])
    return np.linalg.solve(A, Xe.T @ Ye)


def ridge_predict(X, w):
    return np.column_stack([np.ones(len(X)), X]) @ w


def within_day_spearman(score, day_ts, actual, min_n=3) -> float:
    order = np.argsort(day_ts, kind="stable")
    s = np.asarray(score)[order]
    a = np.asarray(actual)[order]
    d = np.asarray(day_ts)[order]
    vals = []
    for dd in np.unique(d):
        idx = d == dd
        ok = np.isfinite(s[idx]) & np.isfinite(a[idx])
        if int(ok.sum()) < min_n:
            continue
        rs = s[idx][ok].argsort().argsort()
        ra = a[idx][ok].argsort().argsort()
        if np.std(rs) > 0:
            vals.append(float(np.corrcoef(rs, ra)[0, 1]))
    return float(np.mean(vals)) if vals else float("nan")


def global_spearman(a, b) -> float:
    ok = np.isfinite(a) & np.isfinite(b)
    if int(ok.sum()) < 3:
        return float("nan")
    return float(np.corrcoef(a[ok].argsort().argsort(), b[ok].argsort().argsort())[0, 1])


def event_lookups(matcher, ev):
    sec = ev["secid"].astype(str).to_numpy()
    d = ev["d_ex"].to_numpy()
    pos_exact = np.array([matcher.lookup(s, x)[0] for s, x in zip(sec, d)], dtype=np.int64)
    exact = np.array([matcher.lookup(s, x)[1] for s, x in zip(sec, d)], dtype=bool)
    pos_prev = np.array([matcher.lookup_prev(s, x) for s, x in zip(sec, d)], dtype=np.int64)
    return pos_exact, exact, pos_prev


class EventMatcher:
    def __init__(self, train_days):
        secid_str = concat_rows(train_days, "secid_str")
        days = np.array([pd.Timestamp(x).value for x in concat_rows(train_days, "day")])
        per: dict[str, list] = {}
        for i in range(len(secid_str)):
            per.setdefault(str(secid_str[i]), []).append((days[i], i))
        self.per = {s: (np.array([x[0] for x in v]), np.array([x[1] for x in v]))
                    for s, v in per.items()}
        self.max_days = {s: ds.max() for s, (ds, _) in self.per.items()}

    def lookup(self, secid, d_ex):
        e = self.per.get(str(secid))
        if e is None:
            return -1, False
        ds, pos = e
        t = pd.Timestamp(d_ex).value
        j = int(np.searchsorted(ds, t, side="right")) - 1
        if j < 0:
            return -1, False
        return int(pos[j]), bool(ds[j] == t)

    def lookup_prev(self, secid, d_ex):
        e = self.per.get(str(secid))
        if e is None:
            return -1
        ds, pos = e
        t = pd.Timestamp(d_ex).value
        j = int(np.searchsorted(ds, t, side="left")) - 1
        return int(pos[j]) if j >= 0 else -1


# ---------------------------------------------------------------------------
# M2
# ---------------------------------------------------------------------------
def m2_prep(df_tr, df_va):
    Xtr, ytr = ep.encode_m2_features(df_tr), ep.m2_direction_target(df_tr)
    Xva, yva = ep.encode_m2_features(df_va), ep.m2_direction_target(df_va)
    tr_mask = np.ones(len(Xtr), dtype=bool)
    Xtr_s, stats = standardize_cols(Xtr, tr_mask)
    Xva_s = np.empty_like(Xva, dtype=np.float64)
    for j in range(Xva.shape[1]):
        mu, sd = stats[j]["mean"], stats[j]["std"]
        c = (Xva[:, j] - mu) / sd
        Xva_s[:, j] = np.where(np.isfinite(c), np.clip(c, -5.0, 5.0), 0.0)
    return Xtr_s, ytr, Xva_s, yva, stats


def flow_reps(encs, X):
    reps = []
    with torch.no_grad():
        for e in encs:
            dev = next(e.parameters()).device
            t = torch.as_tensor(X, dtype=torch.float32, device=dev)
            reps.append(e(t)["rep"].detach().cpu().numpy().astype(np.float32))
    return np.mean(reps, axis=0)


def _m2_prior_days(m2tr) -> dict[str, np.ndarray]:
    per: dict[str, list] = {}
    for name, day in zip(m2tr["name"].astype(str), pd.to_datetime(m2tr["day"])):
        per.setdefault(name, []).append(pd.Timestamp(day).value)
    return {s: np.array(sorted(v)) for s, v in per.items()}


def _prior_flow(per_days, secid, d_ex):
    ds = per_days.get(str(secid))
    if ds is None:
        return None
    t = pd.Timestamp(d_ex).value
    j = int(np.searchsorted(ds, t, side="left")) - 1
    if j < 0:
        return None
    return int(ds[j])           # m2 prior day value (nanosecond)


# ---------------------------------------------------------------------------
# report helpers
# ---------------------------------------------------------------------------
def sk_full(d, score, boot_b, placebo_b):
    return m.sk_stats(d, score, boot_b=boot_b, placebo_b=placebo_b,
                      boot_seed=m.BOOT_SEED, placebo_seed=m.PLACEBO_SEED)


def score_zfam(d, score):
    """zfam-normalise a score array (task: score -> zfam -> sk_stats).

    Rank-invariant for the SK metric (sk_stats ranks within cells), but the
    prescription is applied explicitly.
    """
    df = d.assign(score=np.asarray(score, float))
    return m.zfam(df, "score").to_numpy(float)


def render_md(out: dict) -> str:
    r = out["metrics"]
    L = ["# E2 — Stage A panel-pretrain + M2 flow-pretrain (EVENT-FOUNDRY, T-20261215-45)\n"]
    L.append(f"- git `{out['git_sha']}`, payload `{out['payload_sha256']}`, канон"
             + (" (RERUN)" if out.get("rerun") else "") + f", smoke={r['params']['smoke']}")
    L.append(f"- панель train {r['data']['n_train']} / {r['data']['n_train_days']} дней, "
             f"val {r['data']['n_val']} / {r['data']['n_val_days']} дней, secids "
             f"{r['data']['n_secids']}; событий band-fi {r['data']['n_events']} (PIT "
             f"matched {r['data']['n_events_matched']})")
    L.append(f"- Stage A: 2×Attn(d=64,h=4), ListNet(rank-gauss fwd5)+0.5·fwd21+0.5·recon, "
             f"AdamW lr 3e-4 wd 1e-2, {r['params']['epochs']} эпох, батч 8 дней, "
             f"AMP bf16, seeds {list(r['params']['seeds'])}, deterministic")

    gk = r["gate"]
    L.append(f"\n## Transfer SK (гейт > {r['params']['transfer_gate']})\n"
             f"- ensemble SK point **{gk['sk']['point']:.4f}** CI {gk['sk']['ci95']}, "
             f"LB>0 {gk['sk']['ci_lb_gt_0']}, placebo real {gk['sk']['placebo']['real']:.4f} "
             f"≥ q99 {gk['sk']['placebo']['q99']:.4f} ({gk['sk']['placebo']['pass_q99']}); "
             f"клеток {gk['sk']['n_cells']}, мес {gk['sk']['n_months']}"
             f" → **{'PASS' if r['verdict'] else 'FAIL/kill'}**")
    per_seed = ", ".join(f"s{int(k)}:{v:.4f}" for k, v in r["gate"]["per_seed_sk"].items())
    L.append(f"- per-seed SK: {per_seed}")
    L.append(f"- SK @ d_ex-1 (PIT-1d sensitivity): {r['gate']['sk_prev_day']['point']:.4f} "
             f"CI {r['gate']['sk_prev_day']['ci95']}")
    L.append(f"- BK (ens, X5 caps): Δ {r['gate']['bk']['delta']} %/мес (CI "
             f"{r['gate']['bk']['ci95']}, LB>0 {r['gate']['bk']['ci_lb_gt_0']}); blind "
             f"{r['gate']['bk']['blind_mean']} → model {r['gate']['bk']['model_mean']}")

    L.append(f"\n## Panel-val IC (report)\n")
    L.append(f"- head5: ens {r['val_ic']['head5_ens']:.4f}, per-seed "
             f"{[round(x,4) for x in r['val_ic']['head5_seed']]}")
    L.append(f"- readout(ridge): ens {r['val_ic']['ridge_ens']:.4f}, per-seed "
             f"{[round(x,4) for x in r['val_ic']['ridge_seed']]}; train IC (ens) "
             f"{r['val_ic']['train_ens']:.4f}")

    m2 = r["m2"]
    L.append(f"\n## M2-предобучение (flow → реверс)\n"
             f"- M2 train {m2['n_train']}, val {m2['n_val']}; target tanh(R/{m2['flow_cap']})"
             f"; seeds {list(r['params']['seeds'])}")
    L.append(f"- M2 val Spearman(logit, R) ens {m2['val_spearman']:.4f}, sign-agree "
             f"{m2['val_sign_agree']:.3f}")
    L.append(f"- M2-ablation (covered subset {m2['n_events_covered']} событий): "
             f"SK без M2 {m2['sk_noflow']['point']:.4f} vs с M2 {m2['sk_flow']['point']:.4f}"
             f" → **Δ transfer SK {m2['delta_sk']:+.4f}**; full-events with-M2 SK "
             f"{m2['sk_flow_full']['point']:.4f} (Δ {m2['delta_sk_full']:+.4f})")

    w = r["witness"]
    L.append(f"\n## Детерминизм\n- witness emb sha256 {w['emb_sha']}; "
             f"payload canon {w['payload_canon']}; rerun {w['payload_rerun']}; "
             f"identical {w['identical']}")

    g = out.get("gpu_end", {})
    L.append(f"\n## GPU\n- {g.get('name','')} mem {g.get('mem_used_mb')} MB total {g.get('mem_total_mb')}"
             f" MB; peak torch alloc {r['gpu']['peak_mb']} MB; elapsed {r['gpu']['elapsed_s']} s")
    L.append(f"\n## Итог\n- Вердикт E2: "
             f"{'PASS — transfer SK > 0.03, Stage A переносится → E3' if r['verdict'] else 'FAIL/kill — transfer SK ≤ 0.03, ветка Stage A закрыта (продукт = X5)'}"
             f". panel-val IC, BK, M2-ablation — отчёт, не гейты; `test` не читался/не "
             f"сжигался; frozen read-only; цель/риск/сплит не менялись; живая торговля запрещена (G7/G8).")
    return "\n".join(L) + "\n"


def finalize(out: dict, oler_j: Path, oler_md: Path, canon_payload: str | None) -> dict:
    import copy as _copy
    _hashme = _copy.deepcopy(out)
    for k in HASH_EXCLUDE:
        _hashme.pop(k, None)
    _gpu = _hashme.get("metrics", {}).get("gpu", {})
    _gpu.pop("elapsed_s", None)      # wall-clock timing never in the payload hash
    _gpu.pop("peak_mb", None)        # allocator watermark is not a determinism witness
    payload = hashlib.sha256(json.dumps(_hashme, ensure_ascii=False, sort_keys=True,
                                        default=str).encode("utf-8")).hexdigest()
    out["payload_sha256"] = payload
    out.setdefault("metrics", {})
    out["metrics"].setdefault("witness", {})
    out["metrics"]["witness"].update({"payload_canon": canon_payload or payload,
                                      "payload_rerun": payload,
                                      "identical": canon_payload is not None and
                                      canon_payload == payload})
    oler_j.parent.mkdir(parents=True, exist_ok=True)
    oler_j.write_text(json.dumps(out, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    oler_md.write_text(render_md(out), encoding="utf-8")
    return out


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="E2 Stage A + M2 (T-20261215-45)")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--rerun", action="store_true")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--m2epochs", type=int, default=None)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args(argv)

    smoke = args.smoke
    if not ep.cuda_available() and args.device.startswith("cuda") and not smoke:
        raise SystemExit("E2: CUDA unavailable — fail-fast (RULES §6).")
    stage_epochs = args.epochs if args.epochs is not None else (4 if smoke else 30)
    m2_epochs = args.m2epochs if args.m2epochs is not None else (2 if smoke else 12)
    seeds = (7, 11, 15, 19, 23) if not smoke else (7, 15)
    boot_b = SMOKE_BOOT if smoke else m.BOOT_B
    placebo_b = SMOKE_PLACEBO if smoke else m.PLACEBO_B

    t0 = time.time()
    gpu_start = nvidia_smi()

    # ---- data ---------------------------------------------------------------
    panel = pd.read_parquet(PANEL)
    (train_days, val_days, n_secids, feat_stats, ctx_stats,
     secid_universe, secid2i, feat_df) = build_train_val(panel)
    assert set(feat_df["segment"].unique()) <= {"train", "val"}
    n_train = int(sum(len(d["secid_str"]) for d in train_days))
    n_val = int(sum(len(d["secid_str"]) for d in val_days))
    n_train_days, n_val_days = len(train_days), len(val_days)
    print(f"[E2] panel train {n_train} / {n_train_days} days; val {n_val} / {n_val_days} days")

    ctx_tr = concat_rows(train_days, "ctx_row")
    t5_tr = concat_rows(train_days, "t5")
    ctx_va = concat_rows(val_days, "ctx_row")
    fwd5_va = concat_rows(val_days, "fwd5")
    day_va = concat_rows(val_days, "day")
    fwd5_tr = concat_rows(train_days, "fwd5")
    day_tr = concat_rows(train_days, "day")

    matcher = EventMatcher(train_days)
    ev = m.load_events(pd.read_parquet(SF_DS2))
    ev_sec, ev_d = ev["secid"].astype(str).to_numpy(), ev["d_ex"].to_numpy()
    ev_pos, ev_exact, ev_pos_prev = event_lookups(matcher, ev)
    ev_ok = ev_pos >= 0
    n_ev_ok = int(ev_ok.sum())
    n_exact = int((ev_ok & ev_exact).sum())
    print(f"[E2] events {len(ev)} band-fi; PIT matched {n_ev_ok} (exact {n_exact})")

    pos_clip = ev_pos.clip(min=0)
    pos_prev_clip = ev_pos_prev.clip(min=0)
    ev_use = ev.iloc[np.where(ev_ok)[0]].reset_index(drop=True)

    # ---- Stage A ------------------------------------------------------------
    seed_embs, seed_embs_va, seed_h5, seed_ridge, seed_sk = [], [], [], [], []
    stage_elapsed = {}
    for seed in seeds:
        ts = time.time()
        cfg = ep.PanelConfig(seed=seed, epochs=stage_epochs, device=args.device)
        model = ep.train_panel_encoder(train_days, n_secids, cfg)
        emb_tr = encode_emb(model, train_days, args.device)
        emb_va = encode_emb(model, val_days, args.device)
        h5_va = score_head5(model, val_days, args.device)
        w = ridge_fit(np.column_stack([emb_tr, ctx_tr]), t5_tr)
        r_va = ridge_predict(np.column_stack([emb_va, ctx_va]), w)

        score_ev = ridge_predict(np.column_stack([emb_tr[pos_clip], ctx_tr[pos_clip]]), w)
        sk = sk_full(ev_use, score_zfam(ev_use, score_ev[ev_ok]), boot_b, placebo_b)
        seed_sk.append(sk)
        seed_embs.append(emb_tr)
        seed_embs_va.append(emb_va)
        seed_h5.append(h5_va)
        seed_ridge.append(r_va)
        dt = time.time() - ts
        stage_elapsed[str(seed)] = round(dt, 1)
        print(f"[E2] seed {seed}: {dt:.1f}s transfer SK {sk['point']:.4f} "
              f"CI {[round(x,4) for x in sk['ci95']]}")
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    emb_ens = np.mean(seed_embs, axis=0).astype(np.float32)
    emb_va_ens = np.mean(seed_embs_va, axis=0).astype(np.float32)
    w_ens = ridge_fit(np.column_stack([emb_ens, ctx_tr]), t5_tr)

    # ---- panel-val IC -------------------------------------------------------
    ic_h5_seed = [within_day_spearman(h, day_va, fwd5_va) for h in seed_h5]
    ic_ridge_seed = [within_day_spearman(r, day_va, fwd5_va) for r in seed_ridge]
    ic_h5_ens = within_day_spearman(np.mean(seed_h5, axis=0), day_va, fwd5_va)
    ridge_va_ens = ridge_predict(np.column_stack([emb_va_ens, ctx_va]), w_ens)
    ic_ridge_ens = within_day_spearman(ridge_va_ens, day_va, fwd5_va)
    ic_train_ens = within_day_spearman(ridge_predict(np.column_stack([emb_ens, ctx_tr]), w_ens),
                                       day_tr, fwd5_tr)

    # ---- transfer gate (ensemble) -------------------------------------------
    ev_use = ev.iloc[np.where(ev_ok)[0]].reset_index(drop=True)
    pos_use = pos_clip[ev_ok]
    score_ens_use = ridge_predict(np.column_stack([emb_ens[pos_use], ctx_tr[pos_use]]), w_ens)
    gate_sk = sk_full(ev_use, score_zfam(ev_use, score_ens_use), boot_b, placebo_b)
    gate_bk = m.bk_stats(ev_use, score_zfam(ev_use, score_ens_use),
                         boot_b=boot_b, boot_seed=m.BOOT_SEED)
    # sensitivity: strictly previous PIT day (report-only).  Restrict to events
    # with a strictly-earlier panel day so the SK cell population is NaN-free.
    ok_prev = (ev_pos_prev >= 0)[ev_ok]
    if int(ok_prev.sum()) >= 10:
        pos_prev_use = pos_prev_clip[ev_ok][ok_prev]
        ev_prev = ev_use.iloc[np.where(ok_prev)[0]].reset_index(drop=True)
        sp_prev = ridge_predict(np.column_stack([emb_ens[pos_prev_use],
                                                 ctx_tr[pos_prev_use]]), w_ens)
        sk_prev = sk_full(ev_prev, score_zfam(ev_prev, sp_prev), boot_b, placebo_b)
    else:
        sk_prev = {"point": float("nan"), "ci95": [float("nan"), float("nan")],
                   "placebo": {"real": float("nan"), "q99": float("nan")},
                   "ci_lb_gt_0": False, "n_cells": 0, "n_months": 0}

    verdict = bool(gate_sk["point"] > TRANSFER_GATE)

    # ---- M2 -----------------------------------------------------------------
    m2raw = pd.read_parquet(M2EV)
    m2tr = m2raw[m2raw["segment"] == "train"].reset_index(drop=True)
    m2va = m2raw[m2raw["segment"] == "val"].reset_index(drop=True)
    Xtr_s, ytr, Xva_s, yva, m2_stats = m2_prep(m2tr, m2va)
    encs = []
    for seed in seeds:
        encs.append(ep.train_m2_encoder(Xtr_s, ytr,
                                        ep.M2Config(seed=seed, epochs=m2_epochs,
                                                    device=args.device)))
    logits_va = []
    with torch.no_grad():
        for e in encs:
            dev = next(e.parameters()).device
            logits_va.append(e(torch.as_tensor(Xva_s, dtype=torch.float32, device=dev))
                             ["logit"].detach().cpu().numpy())
    logit_ens = np.mean(logits_va, axis=0)
    m2_val_spearman = global_spearman(logit_ens, yva)
    r_sign = np.sign(m2va["R"].to_numpy(float))
    m2_val_sign_agree = float(np.mean(np.sign(logit_ens) == r_sign))

    # flow rep lookup over all M2 train rows (prior-day features for panel/events)
    m2_prior = _m2_prior_days(m2tr)
    # standardized feature vector per (name, m2day)
    feat_lut: dict[tuple[str, int], np.ndarray] = {}
    for i in range(len(m2tr)):
        feat_lut[(str(m2tr["name"].iloc[i]), pd.Timestamp(m2tr["day"].iloc[i]).value)] = Xtr_s[i]
    # mean-of-seeds rep for the unique feature vectors (batched)
    m2_rep_lut: dict[tuple[str, int], np.ndarray] = {}
    names_days = sorted(set(feat_lut))
    vals = np.array([feat_lut[k] for k in names_days], dtype=np.float64)
    reps = flow_reps(encs, vals)
    for k, rp in zip(names_days, reps):
        m2_rep_lut[k] = rp

    def event_flow(secid, d_ex):
        pv = _prior_flow(m2_prior, secid, d_ex)
        if pv is None:
            return None
        return m2_rep_lut.get((str(secid), int(pv)))

    # covered subset: panel train rows with a prior-M2 flow rep
    tr_secid = concat_rows(train_days, "secid_str")
    tr_day = concat_rows(train_days, "day")
    cov_s = []
    flow_s = []
    for i in range(len(tr_secid)):
        f = event_flow(tr_secid[i], tr_day[i])
        if f is not None:
            cov_s.append(i)
            flow_s.append(f)
    cov_s = np.array(cov_s, dtype=np.int64)
    flow_s = np.array(flow_s, dtype=np.float32)

    # covered events
    cov_e_pos, cov_e_flow = [], []
    for i in range(len(ev)):
        f = event_flow(ev_sec[i], ev_d[i])
        if f is not None:
            cov_e_pos.append(i)
            cov_e_flow.append(f)
    cov_e_pos = np.array(cov_e_pos, dtype=np.int64)
    cov_e_flow = np.array(cov_e_flow, dtype=np.float32)

    if len(cov_e_pos) >= 10:
        S = cov_s
        # map covered event positions (in full `ev`) to ``ev_use`` rows so every
        # SK call below runs on a fully-populated (NaN-free) event population.
        ev_use_pos = np.where(ev_ok)[0]
        pos_to_use = {int(ev_i): k for k, ev_i in enumerate(ev_use_pos)}
        E_use = np.array([pos_to_use[int(i)] for i in cov_e_pos], dtype=np.int64)
        flow_e = np.zeros((len(ev_use), ep.D_FLOW), dtype=np.float64)
        flow_e[E_use] = cov_e_flow
        XA = np.column_stack([emb_ens[S], ctx_tr[S]])
        XB = np.column_stack([emb_ens[S], ctx_tr[S], flow_s])
        wA = ridge_fit(XA, t5_tr[S])
        wB = ridge_fit(XB, t5_tr[S])
        ev_cov = ev_use.iloc[E_use].reset_index(drop=True)
        pos_cov = pos_use[E_use]
        scA_cov = ridge_predict(np.column_stack([emb_ens[pos_cov], ctx_tr[pos_cov]]), wA)
        scB_cov = ridge_predict(np.column_stack([emb_ens[pos_cov], ctx_tr[pos_cov],
                                                 cov_e_flow]), wB)
        skA = sk_full(ev_cov, score_zfam(ev_cov, scA_cov), boot_b, placebo_b)
        skB = sk_full(ev_cov, score_zfam(ev_cov, scB_cov), boot_b, placebo_b)
        # full-events with-M2 (uncovered events get zero flow), same ev_use pop
        scB_full_use = ridge_predict(np.column_stack([emb_ens[pos_use], ctx_tr[pos_use],
                                                      flow_e]), wB)
        skB_full = sk_full(ev_use, score_zfam(ev_use, scB_full_use), boot_b, placebo_b)
    else:
        skA = skB = skB_full = {"point": float("nan"), "ci95": [float("nan"), float("nan")],
                                "placebo": {"real": float("nan"), "q99": float("nan")}}
    delta_sk = float(skB["point"] - skA["point"]) if np.isfinite(skB["point"]) else float("nan")
    delta_sk_full = float(skB_full["point"] - gate_sk["point"]) if \
        np.isfinite(skB_full["point"]) else float("nan")

    # ---- report --------------------------------------------------------------
    peak_mb = round(float(torch.cuda.max_memory_allocated()) / 1e6, 1) if torch.cuda.is_available() else 0.0
    gpu_end = nvidia_smi()
    results = {
        "verdict": verdict,
        "gate": {
            "sk": gate_sk, "bk": gate_bk, "sk_prev_day": sk_prev,
            "per_seed_sk": {str(s): seed_sk[i]["point"] for i, s in enumerate(seeds)},
            "seed_ci": {str(seeds[i]): seed_sk[i]["ci95"] for i in range(len(seeds))},
        },
        "val_ic": {
            "head5_ens": round(ic_h5_ens, 4),
            "head5_seed": [round(x, 4) for x in ic_h5_seed],
            "ridge_ens": round(ic_ridge_ens, 4),
            "ridge_seed": [round(x, 4) for x in ic_ridge_seed],
            "train_ens": round(ic_train_ens, 4),
        },
        "m2": {
            "n_train": int(len(m2tr)), "n_val": int(len(m2va)),
            "val_spearman": round(float(m2_val_spearman), 4),
            "val_sign_agree": round(float(m2_val_sign_agree), 4),
            "flow_cap": M2_FLOW_CAP,
            "n_events_covered": int(len(cov_e_pos)),
            "n_rows_covered": int(len(cov_s)),
            "sk_noflow": skA, "sk_flow": skB, "sk_flow_full": skB_full,
            "delta_sk": round(delta_sk, 4), "delta_sk_full": round(delta_sk_full, 4),
            "train_stats": m2_stats,
        },
        "witness": {"emb_sha": _sha(emb_ens)},
        "data": {"n_train": n_train, "n_val": n_val,
                 "n_train_days": n_train_days, "n_val_days": n_val_days,
                 "n_secids": n_secids, "n_events": int(len(ev)),
                 "n_events_matched": n_ev_ok, "n_exact": n_exact,
                 "panel_train_range": [str(day_tr[0]) if len(day_tr) else "",
                                       str(day_tr[-1]) if len(day_tr) else ""],
                 "event_family": ev["family"].value_counts().to_dict()},
        "params": {"smoke": smoke, "epochs": stage_epochs, "m2_epochs": m2_epochs,
                   "seeds": list(seeds), "boot_b": boot_b, "placebo_b": placebo_b,
                   "transfer_gate": TRANSFER_GATE, "ridge_alpha": RIDGE_ALPHA,
                   "device": args.device},
        "feat_stats": feat_stats, "ctx_stats": ctx_stats,
        "gpu": {"peak_mb": peak_mb, "elapsed_s": round(time.time() - t0, 1),
                "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "",
                "torch": torch.__version__,
                "cuda_available": torch.cuda.is_available(),
                "deterministic_algorithms": "on"},
    }

    canon_payload = None
    if args.rerun and OUT_J.exists():
        canon_payload = json.loads(OUT_J.read_text(encoding="utf-8")).get("payload_sha256")

    out = {
        "wave": "E2", "pre_reg": "T-20261215-45", "git_sha": git_sha(),
        "generated_utc": pd.Timestamp.now("UTC").isoformat(),
        "rerun": bool(args.rerun),
        "gpu_start": gpu_start, "gpu_end": gpu_end,
        "elapsed_s": round(time.time() - t0, 1),
        "stage_elapsed_s": stage_elapsed,
        "metrics": results,
    }

    if smoke:
        out_dir = ROOT / ".tmp"
        out_dir.mkdir(exist_ok=True)
        (out_dir / "ef-e2-20261216-smoke.json").write_text(
            json.dumps(out, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
        md_p = out_dir / "ef-e2-20261216-smoke.md"
        out = finalize(out, out_dir / "ef-e2-20261216-smoke.json",
                       md_p, canon_payload=None)
        print(json.dumps({"smoke": True, "payload_sha256": out["payload_sha256"],
                          "gate_sk": gate_sk["point"], "delta_sk": delta_sk,
                          "val_ic_ridge": ic_ridge_ens}, default=str))
        return 0

    out = finalize(out, OUT_J_RERUN if args.rerun else OUT_J,
                   OUT_MD_RERUN if args.rerun else OUT_MD, canon_payload)
    print(json.dumps({
        "verdict": verdict, "gate_sk": gate_sk["point"], "gate_ci": gate_sk["ci95"],
        "gate_placebo_q99": gate_sk["placebo"]["q99"],
        "sk_prev_day": sk_prev["point"], "bk_delta": gate_bk["delta"],
        "val_ic_ridge": ic_ridge_ens, "val_ic_head5": ic_h5_ens,
        "m2_delta_sk": delta_sk, "m2_delta_sk_full": delta_sk_full,
        "witness_emb_sha": out["metrics"]["witness"]["emb_sha"],
        "payload_sha256": out["payload_sha256"],
        "determinism_identical": out["metrics"]["witness"]["identical"],
        "rerun": bool(args.rerun), "elapsed_s": out["elapsed_s"],
    }, ensure_ascii=False, indent=2, default=str))
    print(f"\nwrote {OUT_J_RERUN if args.rerun else OUT_J}"
          f"\nwrote {OUT_MD_RERUN if args.rerun else OUT_MD}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
