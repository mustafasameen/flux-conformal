"""Stage 06a reader: prints read.txt-style tables from runs/stage06/<cell>/*.csv (formatting only, no recomputation).
Usage: python stages/06a_read.py [OUT_ROOT]   (default $FC_OUT_ROOT or runs/stage06 under FC_ROOT)."""
import json
import os
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent.parent
CELLS = ["spatial_GPP", "spatial_ET", "TA40_GPP", "TA40_ET", "cb_GPP"]


def show(title, df, cols, fmt):
    print(f"\n{title}")
    if df is None:
        print("  (missing)")
        return
    print(df[[c for c in cols if c in df.columns]].to_string(index=False, float_format=lambda v: fmt(v)))


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    root = Path(os.environ.get("FC_ROOT", str(HERE)))
    out = Path(argv[0] if argv else os.environ.get("FC_OUT_ROOT", str(root / "runs" / "stage06")))
    man = out / "manifest.json"
    if not man.exists():
        print(f"MISSING {man}")
        return 1
    m = json.loads(man.read_text())
    print(f"STAGE 06a written {m['written']} dry={m['dry']} seed={m['seed']} n_sim={m['n_sim']} n_boot={m['n_boot']}")
    f4 = lambda v: f"{v:.4f}"
    for cell in CELLS:
        d = out / cell
        if not d.exists():
            continue
        rd = lambda n: pd.read_csv(d / n) if (d / n).exists() else None
        print(f"\n===== {cell}  {m['counts'].get(cell, {})}")
        show("A0 noise floor (site-equal; floors under exact 90% calibration)", rd("a0_floor.csv"),
             ["arm", "n_towers", "obs_D", "floor_D_ind", "floor_D_markov", "mean_rho", "obs_lt80", "floor_lt80_ind", "floor_lt80_markov",
              "obs_lt70", "floor_lt70_ind", "floor_lt70_markov"], f4)
        show("A1 failure distribution", rd("a1_distribution.csv"),
             ["arm", "n_towers", "mean_coverage", "D", "E", "identity_abs_err", "median_coverage", "p10_coverage", "share_lt80", "share_lt70",
              "D_share_worst10", "D_share_worst20", "D_without_worst_tower", "D_without_worst_cluster", "worst_cluster"], f4)
        show("A3 direction", rd("a3_direction_summary.csv"),
             ["arm", "n_towers", "mean_p_minus", "mean_p_plus", "mean_p_other", "median_signed_resid", "n_below80", "n_below80_one_sided",
              "share_below80_one_sided", "n_below80_lower_tail", "n_below80_upper_tail"], f4)
        show("A3 productive periods (top quartile of predicted centre minus other days)", rd("a3_productive.csv"),
             ["arm", "n_towers", "mean_cov_top", "mean_cov_other", "diff", "ci_lo", "ci_hi"], f4)
    print("\ntimings (s):", {k: round(v, 1) for k, v in m["timings_s"].items()})
    return 0


if __name__ == "__main__":
    sys.exit(main())
