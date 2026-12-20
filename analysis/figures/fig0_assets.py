"""Assets for the method figure (fig 0), spatial GPP only. Small CSV/JSON extracts from the stage-02 predictions and the
daily table; no new result. Known answer: per-tower coverage of A9 (split CQR, site-equal) and A8q (distance-weighted CQR,
k=20) recomputed here must equal runs/stage03c/spatial_GPP/per_site.csv on all 40 test towers to 1e-9.
Run inside a batch job with the fc env."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(os.environ.get("FC_ROOT", "."))
sys.path.insert(0, str(ROOT / "src"))
from fluxcp import conformal as cf  # noqa: E402
from fluxcp import controls as ct  # noqa: E402

CELL = "spatial_GPP"
ALPHA = 0.10
TS_SITES = ["US-Tw4", "DE-RuR"]  # the failing Delta wetland and a well-covered grassland (registered per-site rows)
INPUT_SITE = os.environ.get("FC_INPUT_SITE", "DE-RuR")


def main():
    out = Path(os.environ.get("FC_OUT_DIR", str(ROOT / "runs/fig0_assets")))
    out.mkdir(parents=True, exist_ok=True)
    preds_p = ROOT / "runs/stage02" / CELL / "preds.parquet"
    ref_p = ROOT / "runs/stage03c" / CELL / "per_site.csv"
    sites = pd.read_csv(ROOT / "data/daily/sites.csv")
    preds = pd.read_parquet(preds_p)
    print(f"ASSETS preds={preds_p} rows={len(preds)} ref={ref_p} out={out}", flush=True)
    calib = preds[preds["role"] == "calib"].reset_index(drop=True)
    test = preds[preds["role"] == "test"].reset_index(drop=True)

    # A9: split CQR on QRF 5/95, site-equal calibration (as stage 03)
    clo, chi = ct._raw("qrf_q05", "qrf_q95", calib)
    sc = cf.cqr_scores(calib["y"], clo, chi)
    q9 = cf.calibrate(sc, calib["site_id"].to_numpy(), ALPHA, "site_equal")
    tlo, thi = ct._raw("qrf_q05", "qrf_q95", test)
    lo9, hi9 = cf.cqr_interval(tlo, thi, q9)
    # A8q: same score, distance-kernel weights per test tower (k=20 nearest calibration towers), as stage 03b
    lo8, hi8, info = ct.geo_weighted_intervals(calib, test, sites, ALPHA, 20, "cqr_qrf")

    day = test[["site_id", "date", "y"]].copy()
    day["lo_A9"], day["hi_A9"], day["lo_A8q"], day["hi_A8q"] = lo9, hi9, lo8, hi8
    ref = pd.read_csv(ref_p)
    worst = 0.0
    for arm in ("A9", "A8q"):
        mine = ct.per_site_arm(day, arm, ALPHA).set_index("site_id")["coverage"]
        theirs = ref[ref["arm"] == arm].set_index("site_id")["coverage"]
        common = mine.index.intersection(theirs.index)
        d = float(np.abs(mine.loc[common] - theirs.loc[common]).max())
        worst = max(worst, d)
        print(f"KNOWN {arm}: towers mine={len(mine)} ref={len(theirs)} common={len(common)} max|diff|={d:.2e}", flush=True)
        if len(common) != 40:
            worst = max(worst, 1.0)
    ka = "PASS" if worst <= 1e-9 else "FAIL"
    print(f"KNOWN_ANSWER {ka} (max |diff| {worst:.2e})", flush=True)

    # 1. daily series with both intervals at the two towers
    keep = test["site_id"].isin(TS_SITES).to_numpy()
    ts = day[keep].copy()
    ts["xgb_mean"] = test.loc[keep, "xgb_mean"].to_numpy(float)
    ts["qrf_lo"], ts["qrf_hi"] = tlo[keep], thi[keep]
    ts.round(5).to_csv(out / "ts.csv", index=False)

    # 2. calibration scores with their tower
    pd.DataFrame({"site_id": calib["site_id"].to_numpy(), "score": np.round(sc, 5)}).to_csv(out / "calib_scores.csv", index=False)

    # 3. calibration towers with distance and kernel weight to each figure tower (same kernel as geo_weighted_intervals)
    coords = sites.drop_duplicates("site_id").set_index("site_id")
    cs, n = np.unique(calib["site_id"].to_numpy(), return_counts=True)
    tow = pd.DataFrame({"site_id": cs, "n_rows": n, "lat": coords.loc[cs, "tower_lat"].to_numpy(float),
                        "lon": coords.loc[cs, "tower_lon"].to_numpy(float), "igbp": coords.loc[cs, "igbp"].to_numpy()})
    for j in TS_SITES:
        dkm = ct._haversine_km(coords.loc[j, "tower_lat"], coords.loc[j, "tower_lon"], tow["lat"].to_numpy(), tow["lon"].to_numpy())
        b = float(info["b_km"][j])
        tow[f"d_km_{j}"] = np.round(dkm, 2)
        tow[f"beta_{j}"] = np.exp(-(dkm ** 2) / (2.0 * b ** 2))
        chk = abs(float(tow[f"beta_{j}"].sum()) - float(info["sum_beta"][j]))
        print(f"BETA {j}: b_km={b:.1f} sum_beta={tow[f'beta_{j}'].sum():.4f} stored={info['sum_beta'][j]:.4f} diff={chk:.1e}", flush=True)
    tow.to_csv(out / "calib_towers.csv", index=False)

    # 4. sample inputs at one tower: daily GPP, ET and drivers for its best-covered year
    dly = pd.read_parquet(ROOT / "data/daily/daily.parquet")
    print(f"DAILY columns={list(dly.columns)}", flush=True)
    s = dly[dly["site_id"] == INPUT_SITE].copy()
    s["year"] = pd.to_datetime(s["date"]).dt.year
    yr = int(s.groupby("year")["valid_GPP"].sum().idxmax())
    cols = [c for c in ["date", "GPP", "ET", "valid_GPP", "valid_ET", "TA", "SW_IN", "VPD", "EVI", "NIRv", "LST_Day"] if c in s.columns]
    s[s["year"] == yr][cols].to_csv(out / "inputs.csv", index=False)

    meta = {"cell": CELL, "alpha": ALPHA, "known_answer": ka, "known_answer_max_abs_diff": worst,
            "q_A9": float(q9), "q_A8q": {j: float(info["q_by_tower"][j]) for j in TS_SITES},
            "b_km": {j: float(info["b_km"][j]) for j in TS_SITES}, "sum_beta": {j: float(info["sum_beta"][j]) for j in TS_SITES},
            "n_calib_towers": int(len(cs)), "n_calib_rows": int(len(calib)), "n_test_towers": int(test["site_id"].nunique()),
            "input_site": INPUT_SITE, "input_year": yr, "preds": str(preds_p)}
    (out / "q.json").write_text(json.dumps(meta, indent=1))
    print("META " + json.dumps(meta), flush=True)
    print(f"DONE {ka}", flush=True)
    return 0 if ka == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
