#!/usr/bin/env python3
""" L2-1: Bonferroni-adjusted upper bounds of the 03f-A leave-one-out deficit contrast (climate k20 minus uniform widening).

Reads runs/stage03f_A/<cell>/per_tower.csv (rule C_k20: coverage, coverage_wm), resamples towers exactly as
src/fluxcp/property.py boot_stats (4000 draws, default_rng(0), one rng.integers(0, K, K) per draw), checks that the registered
two-sided 97.5% bound in rules.csv is reproduced, and writes one-sided upper bounds at 1 - 0.05/12 and 1 - 0.05/92.
Output: runs/stage03f_B/bonferroni.json.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from fluxcp import property as pr  # noqa: E402

out = {"n_boot": 4000, "seed": 0, "cells": {}}
for cell in ["spatial_GPP", "TA40_GPP", "spatial_ET", "TA40_ET"]:
    t = pd.read_csv(ROOT / f"runs/stage03f_A/{cell}/per_tower.csv")
    t = t[t["rule"] == "C_k20"]
    diff = pr.deficit_per_tower(t["coverage"].to_numpy()) - pr.deficit_per_tower(t["coverage_wm"].to_numpy())
    rng, K = np.random.default_rng(0), len(diff)
    con = np.array([diff[rng.integers(0, K, K)].mean() for _ in range(4000)])
    hi975 = float(np.percentile(con, 97.5))
    ref = float(pd.read_csv(ROOT / f"runs/stage03f_A/{cell}/rules.csv").set_index("rule").loc["C_k20", "con_hi"])
    assert abs(hi975 - ref) < 1e-12, (cell, hi975, ref)
    out["cells"][cell] = {"contrast": float(diff.mean()), "hi_975_registered": hi975,
                          "hi_bonf12": float(np.percentile(con, 100 * (1 - 0.05 / 12))),
                          "hi_bonf92": float(np.percentile(con, 100 * (1 - 0.05 / 92)))}
    print(cell, {k: round(v, 6) for k, v in out["cells"][cell].items()})
(ROOT / "runs/stage03f_B/bonferroni.json").write_text(json.dumps(out, indent=1))
print("wrote runs/stage03f_B/bonferroni.json")
