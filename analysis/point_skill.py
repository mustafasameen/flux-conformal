# Point accuracy of the QRF median (qrf_q50) at the held-out test towers, per cell. Descriptive.
# Usage: python3 analysis/point_skill.py <project root> <cell> [<preds.parquet path>]
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT, cell = Path(sys.argv[1]), sys.argv[2]
src = Path(sys.argv[3]) if len(sys.argv) > 3 else ROOT / f"runs/stage02/{cell}/preds.parquet"
t = pd.read_parquet(src, columns=["site_id", "y", "role", "qrf_q50"])
t = t[(t.role == "test") & t.y.notna() & t.qrf_q50.notna()]


def r2(y, p):
    return 1.0 - float(((y - p) ** 2).sum()) / float(((y - y.mean()) ** 2).sum())


per = []
for s, g in t.groupby("site_id"):
    if len(g) >= 30:
        per.append({"site_id": s, "n": len(g), "r2": r2(g.y, g.qrf_q50),
                    "rmse": float(np.sqrt(((g.y - g.qrf_q50) ** 2).mean()))})
per = pd.DataFrame(per)
out = {"cell": cell, "source": str(src), "n_test_towers": int(t.site_id.nunique()), "n_days": int(len(t)),
       "pooled_r2": r2(t.y, t.qrf_q50), "pooled_rmse": float(np.sqrt(((t.y - t.qrf_q50) ** 2).mean())),
       "mean_bias": float((t.qrf_q50 - t.y).mean()), "n_towers_ge30": int(len(per)),
       "median_tower_r2": float(per.r2.median()), "median_tower_rmse": float(per.rmse.median())}
d = ROOT / f"runs/point_skill/{cell}"
d.mkdir(parents=True, exist_ok=True)
(d / "point_skill.json").write_text(json.dumps(out, indent=1))
per.to_csv(d / "per_tower.csv", index=False)
print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in out.items()}))
