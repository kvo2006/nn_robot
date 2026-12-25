"""A1 (VER-20261221-005-B4) — independent pre-check of df-b1 invariants.

Reads ONLY index.parquet + manifest.json (coordinates/descriptors, no tensor
rows at or after VAL_END). Verifies the claims the canon runner depends on:
  * manifest n_test == 0 (ADR-0044: test never read)
  * index max day <= VAL_END 2025-04-23
  * index.parquet sha256 == manifest files.index.parquet.sha256
  * index.parquet sha256[:16] == 'ede53c8b7bcbf10c' (byte-copy df-h1)
  * n_obs / n_names / n_slots / n_trading_days from manifest
"""
from __future__ import annotations

import hashlib
import json
import sys
from datetime import date
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

DS = ROOT / "data/processed/datasets/df-b1-20261221"
VAL_END = date(2025, 4, 23)
INDEX_SHA16 = "ede53c8b7bcbf10c"
MANIFEST_SHA16 = "a3df12aa3860"

man = json.loads((DS / "manifest.json").read_text(encoding="utf-8"))
idx_path = DS / "index.parquet"
idx_bytes = idx_path.read_bytes()
idx_sha = hashlib.sha256(idx_bytes).hexdigest()

index = pd.read_parquet(idx_path)
max_day = pd.Timestamp(index["day"].max()).date()
n_obs = len(index)

split_counts = index["split"].value_counts().to_dict()
val_days = pd.to_datetime(index.loc[index["split"] == "val", "day"]).dt.date
train_days = pd.to_datetime(index.loc[index["split"] == "train", "day"]).dt.date

print("=== A1 B4 pre-check: df-b1 invariants ===")
print(f"manifest.dataset        = {man['dataset']}")
print(f"manifest.N_obs          = {man['N_obs']}")
print(f"manifest.n_names        = {man['n_names']}")
print(f"manifest.n_slots        = {man['n_slots']}")
print(f"manifest.n_trading_days = {man['n_trading_days']}")
print(f"manifest.n_test         = {man['n_test']}")
print(f"manifest.val_end        = {man['val_end']}")
print(f"index len               = {n_obs}")
print(f"index max day           = {max_day}  (VAL_END {VAL_END})")
print(f"split counts            = {split_counts}")
print(f"train day range         = {min(train_days)} .. {max(train_days)}")
print(f"val day range           = {min(val_days)} .. {max(val_days)}")
print(f"index.parquet sha256    = {idx_sha}")
print(f"manifest file sha256    = {man['files']['index.parquet']['sha256']}")
print(f"INDEX_SHA16 target      = {INDEX_SHA16}")

assert man["n_test"] == 0, "df-b1 n_test != 0 -> test would be present (ADR-0044)"
assert man["dataset"] == "df-b1-20261221"
assert man["N_obs"] == n_obs
assert idx_sha == man["files"]["index.parquet"]["sha256"], "index sha mismatch"
assert idx_sha[:16] == INDEX_SHA16, "index != df-h1 byte-copy"
assert max_day <= VAL_END, f"max_day {max_day} > VAL_END: test would leak"
print("=== pre-check PASS: n_test=0, max_day <= VAL_END, index byte-copy df-h1 ===")
print("val_day_share (rows)    =", round(float((index["split"] == "val").mean()), 6))
print("val_day_share (days)    =", round(len(set(val_days)) /
                                         (len(set(train_days)) + len(set(val_days))), 6))
print("manifest payload prefix =", MANIFEST_SHA16)
