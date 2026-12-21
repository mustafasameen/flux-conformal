"""Synthetic inputs for stage 06b (DRY mode and tests), in the cluster schemas.

make(root, n_cal=40, n_test=8, seed=0) writes under root: data/daily/{sites.csv,daily.parquet}, runs/stage02/<cell>/preds.parquet
(site_id, date, y, role, qrf_q05, qrf_q95), runs/stage03/<cell>/intervals.parquet (test towers, lo_A9/hi_A9) and
runs/stage03f_A/<cell>/{per_tower.csv,rules.csv} (rules G0 and C_k20 computed with fluxcp.property). Calibration towers have 1-6
calendar years of sparse QC days; two towers are single-year and two have very few days, so the eligibility rules have something to drop.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fluxcp import controls as ct  # noqa: E402
from fluxcp import locality as lc  # noqa: E402
from fluxcp import property as pr  # noqa: E402

CELLS = ["spatial_GPP", "spatial_ET", "TA40_GPP", "TA40_ET"]


def _days(rng, n_years, per_year, start):
    out = []
    for y in range(start, start + n_years):
        d = pd.date_range(f"{y}-01-01", f"{y}-12-31")
        k = min(len(d), int(per_year))
        out.append(d[np.sort(rng.choice(len(d), k, replace=False))])
    return out[0].append(out[1:]) if len(out) > 1 else out[0]


def _tower_rows(rng, sid, n_years, per_year, start, bias, sd):
    dates = _days(rng, n_years, per_year, start)
    mu = 5 + 3 * np.sin(2 * np.pi * (dates.dayofyear.to_numpy() - 80) / 365.0)
    y = mu + bias + sd * rng.standard_normal(len(dates))
    return pd.DataFrame({"site_id": sid, "date": dates, "y": y, "qrf_q05": mu - 1.0, "qrf_q95": mu + 1.0})


def make(root, n_cal=40, n_test=8, seed=0):
    root = Path(root)
    rng = np.random.default_rng(seed)
    cal = [f"C{i:02d}" for i in range(n_cal)]
    tst = [f"T{i:02d}" for i in range(n_test)]
    lat = rng.uniform(25, 60, n_cal + n_test)
    lon = rng.uniform(-120, 20, n_cal + n_test)
    sites = pd.DataFrame({"site_id": cal + tst, "igbp": rng.choice(["GRA", "ENF", "CRO"], n_cal + n_test), "tower_lat": lat,
                          "tower_lon": lon, "n_days": 1000})
    for c in ("n_days_valid_GPP", "n_days_valid_ET"):
        sites[c] = 800
    sites["split_spatial"] = ["train"] * n_cal + ["test"] * n_test
    sites["split_TA40"] = ["train"] * n_cal + ["test"] * n_test
    sites["fold_spatial"] = 1
    sites["fold_TA40"] = 1
    (root / "data/daily").mkdir(parents=True, exist_ok=True)
    sites.to_csv(root / "data/daily/sites.csv", index=False)
    drv = []
    for i, s in enumerate(cal + tst):
        m = rng.normal(size=len(lc.DRIVER_COLS))
        a = pd.DataFrame(m + 0.3 * rng.standard_normal((20, len(lc.DRIVER_COLS))), columns=lc.DRIVER_COLS)
        a.insert(0, "site_id", s)
        drv.append(a)
    pd.concat(drv).to_parquet(root / "data/daily/daily.parquet")
    # per-tower plan, shared by all cells (the two splits share towers); stable bias plus a cell-specific draw
    plan = []
    for i, s in enumerate(cal):
        if i == 0:
            ny, py = 1, 200          # single-year: ineligible
        elif i == 1:
            ny, py = 4, 12           # too few days per block: ineligible at 60+
        else:
            ny, py = int(rng.integers(3, 7)), int(rng.integers(90, 160))
        plan.append((s, ny, py, int(rng.integers(2005, 2012)), rng.normal(0, 0.6), rng.uniform(0.4, 0.9)))
    for ci, cell in enumerate(CELLS):
        r = np.random.default_rng(seed + 100 + ci)
        frames = []
        for s, ny, py, st, b, sd in plan:
            f = _tower_rows(r, s, ny, py, st, b, sd)
            f["role"] = "calib"
            frames.append(f)
        for s in tst:
            f = _tower_rows(r, s, 3, 120, 2012, r.normal(0, 0.6), 0.6)
            f["role"] = "test"
            frames.append(f)
        P = pd.concat(frames, ignore_index=True)
        d2 = root / f"runs/stage02/{cell}"
        d2.mkdir(parents=True, exist_ok=True)
        P.to_parquet(d2 / "preds.parquet")
        T = P[P.role == "test"]
        iv = pd.DataFrame({"site_id": T.site_id.to_numpy(), "date": T.date.to_numpy(), "y": T.y.to_numpy(), "igbp": "GRA",
                           "lo_A9": T.qrf_q05.to_numpy() - 0.1, "hi_A9": T.qrf_q95.to_numpy() + 0.1})
        d3 = root / f"runs/stage03/{cell}"
        d3.mkdir(parents=True, exist_ok=True)
        iv.to_parquet(d3 / "intervals.parquet")
        # 03f-style per_tower.csv / rules.csv for G0 and C_k20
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
            rows.append({"rule": name, "D_rule": float(pr.deficit_per_tower(cov).mean()), "mean_width": Tw.mean_floored_width(q),
                         "wm_c": c})
        d4 = root / f"runs/stage03f_A/{cell}"
        d4.mkdir(parents=True, exist_ok=True)
        pd.concat(per).to_csv(d4 / "per_tower.csv", index=False)
        pd.DataFrame(rows).to_csv(d4 / "rules.csv", index=False)
    return root


if __name__ == "__main__":
    print(make(sys.argv[1] if len(sys.argv) > 1 else "fixture_06b"))
