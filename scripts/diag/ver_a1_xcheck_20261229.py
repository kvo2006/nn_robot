"""A1 cross-check: my own G (ver_a1_m1a_s) vs reference mechanism build_m1 (M1a_s).

Run AFTER ver_a1_m1a_s_20261229.py. Reads only the mechanism CODE (build_m1 from
surge_g4_screen_20261229.py) — NOT reports/g4-*.json/md (wave answer).
"""
from __future__ import annotations
import importlib.util
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
for _p in ("src", "scripts", "scripts/diag"):
    if str(ROOT / _p) not in sys.path:
        sys.path.insert(0, str(ROOT / _p))

G4 = ROOT / "scripts" / "diag" / "surge_g4_screen_20261229.py"
BATTERY = ROOT / "scripts" / "diag" / "surge_cand2_accept_20261228.py"
GBDT70_NPZ = ROOT / "reports" / "surge-cand3-gbdt70.S.npz"


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


b = load_module(BATTERY, "cand2_battery_lib2")
g4 = load_module(G4, "g4_screen_lib")

b._SCORE_PATH = str(GBDT70_NPZ)
b._shared.cache_clear()
sh = b._shared()
panel = sh["panel"]
secids = list(panel.secids)
n, m = panel.n, panel.m
print("panel", n, m)

# my G (re-invoke own build)
import ver_a1_m1a_s_20261229 as mine
div = pd.read_parquet(mine.DIV_PARQUET)
G_mine, diag = mine.build_m1a_s(panel, div)

# reference build_m1 (M1a_s key)
mech = g4.build_m1(panel)
G_ref = np.asarray(mech["M1a_s"], dtype=np.float64)
assert G_ref.shape == G_mine.shape, (G_ref.shape, G_mine.shape)

# elementwise compare (only where either is finite)
agree = np.equal(np.nan_to_num(G_mine, nan=np.nan), np.nan_to_num(G_ref, nan=np.nan))
mask_any = np.isfinite(G_mine) | np.isfinite(G_ref)
n_any = int(mask_any.sum())
n_eq = int((agree & mask_any).sum())
diff = np.abs(np.where(np.isfinite(G_mine), G_mine, 0.0) - np.where(np.isfinite(G_ref), G_ref, 0.0))
max_abs_diff = float(diff[mask_any].max()) if mask_any.any() else 0.0
print(f"cells: any={n_any} equal={n_eq} mismatch={n_any - n_eq} max_abs_diff={max_abs_diff:.3e}")
print("finite mine/ref:", int(np.isfinite(G_mine).sum()), int(np.isfinite(G_ref).sum()))
print("M1a_s ref finite:", int(np.isfinite(G_ref).sum()))
print("my diag:", json.dumps(diag))
