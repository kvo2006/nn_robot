"""A1: verify frozen artifact JSON/CSV composition + internal sha256 consistency."""
from __future__ import annotations
import hashlib
import json
import pandas as pd

RUN = "D:/Projects/nn_robot/data/reference/tradable_universe/RUN-20261228-g1"
REPORT = "D:/Projects/nn_robot/reports/g1-tradable-20261229.json"

uni = json.load(open(f"{RUN}/universe.json", encoding="utf-8"))
csv = pd.read_csv(f"{RUN}/universe.csv")
rep = json.load(open(REPORT, encoding="utf-8"))["universe"]

# recompute canonical sha from the frozen json lists (same recipe as script)
canon = json.dumps({"shortable": uni["shortable"], "tradable": uni["tradable"]},
                   sort_keys=True, ensure_ascii=False).encode("utf-8")
sha = hashlib.sha256(canon).hexdigest()
print("frozen json -> sha:", sha)
print("json universe_sha256:", uni["universe_sha256"])
print("report universe_sha256:", rep["universe_sha256"])
print("sha matches json block:", sha == uni["universe_sha256"])

# composition consistency frozen-json vs csv vs report
from_json_short = set(uni["shortable"]); from_json_trad = set(uni["tradable"])
from_csv_short = set(csv.loc[csv["in_shortable"] == 1, "secid"].astype(str))
from_csv_trad = set(csv.loc[csv["in_tradable"] == 1, "secid"].astype(str))
from_rep_short = set(rep["shortable"]); from_rep_trad = set(rep["tradable"])
print("json==csv shortable:", from_json_short == from_csv_short,
      "| json==csv tradable:", from_json_trad == from_csv_trad)
print("json==report shortable:", from_json_short == from_rep_short,
      "| json==report tradable:", from_json_trad == from_rep_trad)
print("as_of:", uni.get("as_of_utc"))
