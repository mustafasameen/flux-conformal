"""Synthetic inputs for stage 06a (DRY mode and tests), in the schemas of the real inputs under the same relative paths:
data/daily/sites.csv, runs/stage03/<cell>/intervals.parquet, runs/stage02/<cell>/preds.parquet,
runs/stage05c_cb_test/GPP/intervals.parquet, runs/stage05a_cb_audit/sites.csv, runs/stage05b_cb_models/GPP_calib_fixture.parquet.
Small: 24 calibration and 20 test towers per cell, 150-250 days each, daily dates. Usage: python tools/make_fixture_06a.py OUT_ROOT"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

CELLS = ["spatial_GPP", "spatial_ET", "TA40_GPP", "TA40_ET"]


def tower_days(rng, sid, n, f, phi=0.3, start="2015-01-01", bias=0.0):
    """One tower: predicted quantiles mu -/+ 1.645 s around a seasonal centre; truth = mu + bias + AR(1) noise of sd f * s."""
    t = np.arange(n)
    mu = 5.0 + 3.0 * np.sin(2 * np.pi * t / 365.0)
    s = 1.0
    e = np.empty(n)
    e[0] = rng.normal()
    for i in range(1, n):
        e[i] = phi * e[i - 1] + np.sqrt(1 - phi ** 2) * rng.normal()
    y = mu + bias + f * s * e
    d = pd.DataFrame({"site_id": sid, "date": pd.date_range(start, periods=n), "y": y,
                      "qrf_q05": mu - 1.645 * s, "qrf_q95": mu + 1.645 * s})
    return d


def build(root, seed=0, n_cal=24, n_test=20):
    root = Path(root)
    rng = np.random.default_rng(seed)
    cal_ids = [f"C{i:02d}" for i in range(n_cal)]
    tst_ids = [f"T{i:02d}" for i in range(n_test + 10)]
    # sites: two pairs of test towers within 50 km (clusters), the rest far apart
    rows = []
    for i, sid in enumerate(cal_ids + tst_ids):
        lat, lon = 30.0 + 0.9 * (i % 12) + rng.normal(0, 0.05), -100.0 + 1.3 * (i // 12) * 3 + 2.1 * (i % 7)
        rows.append({"site_id": sid, "igbp": "GRA", "tower_lat": lat, "tower_lon": lon})
    sites = pd.DataFrame(rows).set_index("site_id")
    sites.loc["T01", ["tower_lat", "tower_lon"]] = sites.loc["T00", ["tower_lat", "tower_lon"]].to_numpy() + [0.05, 0.05]
    sites.loc["T13", ["tower_lat", "tower_lon"]] = sites.loc["T12", ["tower_lat", "tower_lon"]].to_numpy() + [0.1, 0.0]
    sites = sites.reset_index()
    sites["n_days"], sites["n_days_valid_GPP"], sites["n_days_valid_ET"] = 200, 200, 200
    sites["split_spatial"] = np.where(sites["site_id"].isin([f"T{i:02d}" for i in range(0, n_test)]), "test",
                                      np.where(sites["site_id"].isin(cal_ids), "train", "val"))
    sites["fold_spatial"] = -1
    sites["split_TA40"] = np.where(sites["site_id"].isin([f"T{i:02d}" for i in range(10, 10 + n_test)]), "test",
                                   np.where(sites["site_id"].isin(cal_ids), "train", "val"))
    sites["fold_TA40"] = -1
    (root / "data" / "daily").mkdir(parents=True, exist_ok=True)
    sites.to_csv(root / "data" / "daily" / "sites.csv", index=False)

    for cell in CELLS:
        split = cell.split("_")[0]
        tids = sites.loc[sites[f"split_{split}"] == "test", "site_id"].tolist()
        frames = []
        for j, sid in enumerate(tids):
            f = 0.9 + 0.8 * rng.random() + (0.5 if j % 7 == 0 else 0.0)
            frames.append(tower_days(rng, sid, int(rng.integers(150, 251)), f, phi=0.1 + 0.5 * rng.random()))
        d = pd.concat(frames, ignore_index=True)
        d["igbp"] = "GRA"
        out = d[["site_id", "date", "y", "igbp"]].copy()
        for arm, q in (("A9", 0.25), ("A4", 0.15)):
            out[f"lo_{arm}"], out[f"hi_{arm}"] = d["qrf_q05"] - q, d["qrf_q95"] + q
        out["lo_A1"], out["hi_A1"] = d["qrf_q05"], d["qrf_q95"]
        for arm in ("A0", "A2", "A3", "A5", "A6"):
            out[f"lo_{arm}"], out[f"hi_{arm}"] = d["qrf_q05"] - 0.1, d["qrf_q95"] + 0.1
        p = root / "runs" / "stage03" / cell
        p.mkdir(parents=True, exist_ok=True)
        out.to_parquet(p / "intervals.parquet", index=False)
        cal = pd.concat([tower_days(rng, sid, int(rng.integers(150, 251)), 0.9 + 0.6 * rng.random()) for sid in cal_ids],
                        ignore_index=True)
        cal["role"], cal["fit"] = "calib", "0"
        for c in ("xgb_mean", "lgb_q05", "lgb_q95", "qrf_q50"):
            cal[c] = 0.0
        p = root / "runs" / "stage02" / cell
        p.mkdir(parents=True, exist_ok=True)
        cal.to_parquet(p / "preds.parquet", index=False)

    # CarbonBench: 24 calibration towers, 20 test towers, rule / wm arms
    cb_t = [f"B{i:02d}" for i in range(n_test)]
    cb_c = [f"K{i:02d}" for i in range(n_cal)]
    frames = [tower_days(rng, sid, int(rng.integers(150, 251)), 0.9 + 0.8 * rng.random()) for sid in cb_t]
    d = pd.concat(frames, ignore_index=True)
    d["lo_rule"], d["hi_rule"] = d["qrf_q05"] - 0.2, d["qrf_q95"] + 0.2
    d["empty_rule"] = False
    d["lo_wm"], d["hi_wm"] = d["qrf_q05"] - 0.22, d["qrf_q95"] + 0.22
    d["empty_wm"] = False
    p = root / "runs" / "stage05c_cb_test" / "GPP"
    p.mkdir(parents=True, exist_ok=True)
    d[["site_id", "date", "y", "lo_rule", "hi_rule", "empty_rule", "lo_wm", "hi_wm", "empty_wm", "qrf_q05", "qrf_q95"]] \
        .to_parquet(p / "intervals.parquet", index=False)
    cal = pd.concat([tower_days(rng, sid, int(rng.integers(150, 251)), 0.9 + 0.6 * rng.random()) for sid in cb_c], ignore_index=True)
    p = root / "runs" / "stage05b_cb_models"
    p.mkdir(parents=True, exist_ok=True)
    cal.to_parquet(p / "GPP_calib_fixture.parquet", index=False)
    a = root / "runs" / "stage05a_cb_audit"
    a.mkdir(parents=True, exist_ok=True)
    au = pd.DataFrame({"site": cb_c + cb_t, "lat": 40.0 + 0.8 * np.arange(len(cb_c + cb_t)), "lon": -90.0 + 1.1 * np.arange(len(cb_c + cb_t)),
                       "role": ["calibration"] * len(cb_c) + ["test"] * len(cb_t)})
    au.loc[au["site"] == "B01", ["lat", "lon"]] = au.loc[au["site"] == "B00", ["lat", "lon"]].to_numpy()[0] + [0.05, 0.0]
    au.to_csv(a / "sites.csv", index=False)
    return root


if __name__ == "__main__":
    build(sys.argv[1])
    print("fixture written to", sys.argv[1])
