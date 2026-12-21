"""Synthetic inputs for stage 06c (DRY mode and tests): the 06b fixture, with calibration outcomes and qrf_q50 rewritten.

make(root, planted=True, seed=0, n_cal=40, n_test=8): calls make_fixture_06b.make(root), then for every cell rewrites the calibration rows
of runs/stage02/<cell>/preds.parquet: qrf_q50 = (q05 + q95) / 2 (so q05 < q50 < q95) and y = q50 + bias + sd_i * noise. Quantile columns and
all test rows are untouched, so runs/stage03 intervals stay valid; runs/stage03f_A/<cell>/{per_tower,rules}.csv are recomputed from the
new calibration scores exactly as 06b's fixture does (rules G0 and C_k20).
planted=True : each calibration tower has one persistent bias (sd 0.8, same sign and size in every year, hence S1 high) shared by its
               GPP and ET cells and both splits, plus a small per-cell deviation (sd 0.15), so J1 is clearly positive.
planted=False: the bias is redrawn independently per calendar year and per cell (blocks and fluxes unrelated).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "src"))
import make_fixture_06b as f6  # noqa: E402
from fluxcp import controls as ct  # noqa: E402
from fluxcp import locality as lc  # noqa: E402
from fluxcp import property as pr  # noqa: E402

CELLS = f6.CELLS
BIAS_SD = 0.8
DEV_SD = 0.15


def _write_g0(root, cell, P):
    C = P[P.role == "calib"].reset_index(drop=True)
    lo, hi = ct._raw("qrf_q05", "qrf_q95", C)
    sc = np.maximum(lo - C.y.to_numpy(), C.y.to_numpy() - hi)
    Tw = pr.CalTowers(C.site_id.to_numpy(), sc, hi - lo)
    ids = list(Tw.ids)
    V0 = lc.driver_vectors(pd.read_parquet(root / "data/daily/daily.parquet"))
    V = lc.zscore_nontest(V0, ids).loc[ids]
    X = V.to_numpy(float)
    D = np.sqrt(np.maximum(0, ((X[:, None, :] - X[None, :, :]) ** 2).sum(-1)))
    q0, _ = pr.rule_g0(Tw)
    qk, _ = pr.rule_kernel(Tw, D, ("knn", 20))
    per, rows = [], []
    for name, q in (("G0", q0), ("C_k20", qk)):
        cov = Tw.coverage(q)
        c, err, _ = pr.width_matched_constant(Tw, q)
        per.append(pd.DataFrame({"rule": name, "site_id": ids, "q_hat": q, "q_own": Tw.q_own, "coverage": cov,
                                 "coverage_wm": Tw.coverage(np.full(Tw.K, c)), "n_days": Tw.N}))
        rows.append({"rule": name, "D_rule": float(pr.deficit_per_tower(cov).mean()), "mean_width": Tw.mean_floored_width(q), "wm_c": c})
    d4 = root / f"runs/stage03f_A/{cell}"
    pd.concat(per).to_csv(d4 / "per_tower.csv", index=False)
    pd.DataFrame(rows).to_csv(d4 / "rules.csv", index=False)


def make(root, planted=True, seed=0, n_cal=40, n_test=8):
    root = Path(root)
    f6.make(root, n_cal=n_cal, n_test=n_test, seed=seed)
    rng = np.random.default_rng(seed + 500)
    cal = [f"C{i:02d}" for i in range(n_cal)]
    site_bias = {s: float(rng.normal(0, BIAS_SD)) for s in cal}
    site_sd = {s: float(rng.uniform(0.3, 0.6)) for s in cal}
    for ci, cell in enumerate(CELLS):
        r = np.random.default_rng(seed + 900 + ci)
        pp = root / f"runs/stage02/{cell}/preds.parquet"
        P = pd.read_parquet(pp)
        P["qrf_q50"] = 0.5 * (P.qrf_q05 + P.qrf_q95)
        dev = {s: float(r.normal(0, DEV_SD)) for s in cal}
        yb = {}   # independent draws, per (site, year)
        yrs = pd.to_datetime(P["date"]).dt.year.to_numpy()
        new_y = P["y"].to_numpy(float).copy()
        for k in np.nonzero((P.role == "calib").to_numpy())[0]:
            s = P.site_id.iat[k]
            if planted:
                b = site_bias[s] + dev[s]
            else:
                key = (s, int(yrs[k]))
                if key not in yb:
                    yb[key] = float(r.normal(0, BIAS_SD))
                b = yb[key]
            new_y[k] = P.qrf_q50.iat[k] + b + site_sd[s] * r.standard_normal()
        P["y"] = new_y
        P.to_parquet(pp)
        _write_g0(root, cell, P)
    return root


if __name__ == "__main__":
    print(make(sys.argv[1] if len(sys.argv) > 1 else "fixture_06c"))
