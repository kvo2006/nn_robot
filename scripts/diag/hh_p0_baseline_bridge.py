"""HH-P0 / D — мост базовой модели: LGBM на df-d2-20261219, train → val.

Probe (не гейт, CPU): цель ret_net_h8 в двух видах — MSE и кросс-секционный
rank-pct (`groupby(slot_row).rank(pct=True)`); signed top-5 EV на val
(2024-06-04…2025-04-23, 17 260 ставок), IC, важности; вариант без дивидендных
признаков (кавеат PIT `days_to_div`). Воспроизводит таблицу D отчёта
reports/hh-p0-20261220.md. `test` не читается."""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from nn_robot.signal import hg_hourly_judge as hj  # noqa: E402
from nn_robot.data.hg_d0_stats import forward_own_returns  # noqa: E402

CACHE = ROOT / "data/processed/datasets/df-d2-20261219"
t0 = time.time()
idx = pd.read_parquet(CACHE / "index.parquet")
feat_names = json.loads((CACHE / "feature_names.json").read_text())
tgt_names = json.loads((CACHE / "target_names.json").read_text())
X = np.memmap(CACHE / "features.raw", dtype=np.float16, mode="r",
              shape=(len(idx), len(feat_names))).astype(np.float32)
T = np.memmap(CACHE / "targets.raw", dtype=np.float32, mode="r",
              shape=(len(idx), len(tgt_names)))
y = np.asarray(T[:, tgt_names.index("ret_net_h8")], dtype=np.float32)
split = idx["split"].to_numpy()
print("loaded", X.shape, "split", pd.Series(split).value_counts().to_dict(), round(time.time() - t0, 1))

import lightgbm as lgb  # noqa: E402

tr = (split == "train") & np.isfinite(y)
va = (split == "val") & np.isfinite(y)
t1 = time.time()
model = lgb.LGBMRegressor(n_estimators=400, learning_rate=0.05, num_leaves=63,
                          subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                          min_child_samples=200, n_jobs=12, verbose=-1, random_state=0)
model.fit(X[tr], y[tr])
print("fit sec", round(time.time() - t1, 1))
pred = np.full(len(idx), np.nan, dtype=np.float32)
pred[va] = model.predict(X[va])

# ---- variant B: target = per-slot rank pct of ret_net_h8 (cross-sectional objective)
yf = pd.Series(np.where(np.isfinite(y), y, np.nan))
grp = idx["slot_row"].to_numpy()
yr = yf.groupby(grp).rank(pct=True).to_numpy()
tr2 = (split == "train") & np.isfinite(yr)
va2 = (split == "val") & np.isfinite(yr)
m2 = lgb.LGBMRegressor(n_estimators=400, learning_rate=0.05, num_leaves=63,
                       subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                       min_child_samples=200, n_jobs=12, verbose=-1, random_state=0)
m2.fit(X[tr2], yr[tr2])
pred2 = np.full(len(idx), np.nan, dtype=np.float32)
pred2[va2] = m2.predict(X[va2])
print("rank-pct target fitted")

h = pd.read_parquet(ROOT / ".tmp/hg_hourly_300.parquet")
panel = hj.build_hourly_panels(h)
ent = pd.read_parquet(ROOT / ".tmp/hg_hourly_entry_300.parquet")
n, m = panel.close.shape
S = np.full((n, m), np.nan)
S[idx["slot_row"].to_numpy(), idx["name_col"].to_numpy()] = pred
val_days = sorted(idx.loc[split == "val", "day"].unique())
val_start = int(np.searchsorted(panel.day_idx, np.searchsorted(sorted(set(panel.day_idx)), 0), side="left"))
# first slot row of val
first_val_slot = int(idx.loc[split == "val", "slot_row"].min())
print("val start slot", first_val_slot, "val days", len(val_days), val_days[0], val_days[-1])
np.save(ROOT / ".tmp/exp5_S.npy", S)
S2 = np.full((n, m), np.nan)
S2[idx["slot_row"].to_numpy(), idx["name_col"].to_numpy()] = pred2
np.save(ROOT / ".tmp/hh_p0_S_all.npy", S2)

C, Hi, Lo, Op = panel.close, panel.high, panel.low, panel.open
fwd8 = forward_own_returns(C, 8)
warm0 = first_val_slot
# top-k EV metric on val
nets, brs = [], []
for s in range(warm0, n):
    row = S[s]
    fin = np.isfinite(row) & np.isfinite(C[s]) & np.isfinite(fwd8[s])
    ii = np.flatnonzero(fin)
    if len(ii) < 5:
        continue
    top = ii[np.argsort(-row[ii], kind="stable")[:5]]
    nets.extend((fwd8[s, top] * 1e4 - 14.5).tolist())
a = np.asarray(nets)
print("VAL top-k EV per bet bp", round(float(a.mean()), 2), "se", round(float(a.std() / np.sqrt(len(a))), 2),
      "n", len(a), "net+", round(float((a > 0).mean()), 3))
for tag, SS in (("rankPct", S2), ("random", None)):
    if SS is None:
        rng = np.random.default_rng(11)
        SS = np.where(np.isfinite(C), rng.normal(size=C.shape), np.nan)
    nn, ic = [], []
    from scipy.stats import spearmanr
    for s in range(warm0, n):
        row = SS[s]
        fin = np.isfinite(row) & np.isfinite(C[s]) & np.isfinite(fwd8[s])
        ii = np.flatnonzero(fin)
        if len(ii) < 20:
            continue
        rho = spearmanr(row[ii], fwd8[s, ii]).statistic
        if np.isfinite(rho):
            ic.append(rho)
        top = ii[np.argsort(-row[ii], kind="stable")[:5]]
        nn.extend((fwd8[s, top] * 1e4 - 14.5).tolist())
    a2 = np.asarray(nn)
    print(tag, "top-k EV bp", round(float(a2.mean()), 2), "se", round(float(a2.std() / np.sqrt(len(a2))), 2),
          "IC", round(float(np.mean(ic)), 4), "n", len(a2))
    # signed bet: top-5 by |score - mean|, side = sign(score - mean)
    ns = []
    for s in range(warm0, n):
        row = SS[s]
        fin = np.isfinite(row) & np.isfinite(C[s]) & np.isfinite(fwd8[s])
        ii = np.flatnonzero(fin)
        if len(ii) < 20:
            continue
        rr = row[ii] - np.mean(row[ii])
        top = ii[np.argsort(-np.abs(rr), kind="stable")[:5]]
        sg = np.sign(row[top] - np.mean(row[ii]))
        ns.extend((sg * fwd8[s, top] * 1e4 - 14.5).tolist())
    a3 = np.asarray(ns)
    print(tag, "SIGNED top5 EV bp", round(float(a3.mean()), 2), "se", round(float(a3.std() / np.sqrt(len(a3))), 2),
          "net+", round(float((a3 > 0).mean()), 3))
print("elapsed", round(time.time() - t0, 1))

# ---- feature importance + variant C: drop dividend features (lookahead caveat)
imp = pd.Series(model.feature_importances_, index=feat_names).sort_values(ascending=False)
print("top importances (MSE model):", imp.head(12).round(1).to_dict())
imp2 = pd.Series(m2.feature_importances_, index=feat_names).sort_values(ascending=False)
print("top importances (rank model):", imp2.head(12).round(1).to_dict())
drop = [feat_names.index(c) for c in ("days_to_div", "div_pre_window", "div_ex_day") if c in feat_names]
keep = [i for i in range(len(feat_names)) if i not in drop]
m3 = lgb.LGBMRegressor(n_estimators=400, learning_rate=0.05, num_leaves=63,
                       subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                       min_child_samples=200, n_jobs=12, verbose=-1, random_state=0)
m3.fit(X[tr2][:, keep], yr[tr2])
pred3 = np.full(len(idx), np.nan, dtype=np.float32)
pred3[va2] = m3.predict(X[va2][:, keep])
S3 = np.full((n, m), np.nan)
S3[idx["slot_row"].to_numpy(), idx["name_col"].to_numpy()] = pred3
np.save(ROOT / ".tmp/hh_p0_S_nodiv.npy", S3)
net3, ic3 = [], []
from scipy.stats import spearmanr as _sp
for s in range(warm0, n):
    row = S3[s]
    fin = np.isfinite(row) & np.isfinite(C[s]) & np.isfinite(fwd8[s])
    ii = np.flatnonzero(fin)
    if len(ii) < 20:
        continue
    rr = row[ii] - np.mean(row[ii])
    top = ii[np.argsort(-np.abs(rr), kind="stable")[:5]]
    sg = np.sign(row[top] - np.mean(row[ii]))
    net3.extend((sg * fwd8[s, top] * 1e4 - 14.5).tolist())
    rho = _sp(row[ii], fwd8[s, ii]).statistic
    if np.isfinite(rho):
        ic3.append(rho)
a4 = np.asarray(net3)
print("noDiv SIGNED top5 EV bp", round(float(a4.mean()), 2), "se", round(float(a4.std() / np.sqrt(len(a4))), 2),
      "IC", round(float(np.mean(ic3)), 4))
print("elapsed2", round(time.time() - t0, 1))

