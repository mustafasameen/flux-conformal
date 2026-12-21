"""Stage 06b reader: prints the stage's tables as written (formatting only, no recomputation). Usage: 06b_read.py [out_root]."""
import json
import os
import sys
from pathlib import Path

import pandas as pd

root = Path(os.environ.get("FC_ROOT", "."))
out = Path(sys.argv[1] if len(sys.argv) > 1 else os.environ.get("FC_OUT_ROOT", str(root / "runs/stage06")))
pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 30)
pd.set_option("display.max_rows", 400)
fmt = lambda x: f"{x:.4f}"
for cell in ["spatial_GPP", "spatial_ET", "TA40_GPP", "TA40_ET"]:
    d = out / cell
    if not (d / "a2_persistence.csv").exists():
        continue
    print(f"\n===== {cell} =====")
    mf = d / "manifest_06b.json"
    if mf.exists():
        m = json.loads(mf.read_text())
        print("date column:", m["date_column"], "| eligible:", m["eligible_counts"])
    p = pd.read_csv(d / "a2_persistence.csv")
    print("\nA2 persistence (primary: population calib, variant std, min_days 100)")
    print(p.to_string(index=False, float_format=fmt))
    print("\nA2b prediction of late q_own")
    print(pd.read_csv(d / "a2b_prediction.csv").to_string(index=False, float_format=fmt))
    print("\nA4 magnitude vs targeting")
    print(pd.read_csv(d / "a4_targeting.csv").to_string(index=False, float_format=fmt))
