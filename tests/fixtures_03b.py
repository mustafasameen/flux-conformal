"""Synthetic stage-02-shaped inputs for stage 03b: preds.parquet per cell (roles calib/test/test_fold, fit 0-9 + full),
sites.csv with coordinates, a stage-02 manifest, and a stage-03 summary.csv made by running evaluate.build_arms.

    python tests/fixtures_03b.py <out_dir>

writes <out_dir>/daily/sites.csv, <out_dir>/stage02/<cell>/{preds.parquet,manifest.json} and
<out_dir>/stage03/<cell>/summary.csv for the four cells."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from fluxcp import evaluate as ev  # noqa: E402

DELTA = ["US-Sne", "US-Snf", "US-Tw1", "US-Tw3", "US-Tw4"]
SOUTHEAST = ev.SOUTHEAST
TEST_IDS = DELTA + SOUTHEAST + ["US-ONA"] + [f"TST{i:02d}" for i in range(18)]
N_CAL_SITES, N_FOLDS = 150, 10


def make_sites(seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for i, sid in enumerate(TEST_IDS):
        if sid in DELTA:
            lat, lon = 38.1 + 0.02 * rng.random(), -121.6 + 0.02 * rng.random()
        elif sid in SOUTHEAST:
            lat, lon = 30 + 5 * rng.random(), -85 + 8 * rng.random()
        else:
            lat, lon = rng.uniform(-40, 60), rng.uniform(-120, 150)
        rows.append((sid, ["ENF", "GRA", "DBF"][i % 3], lat, lon, "test", -1, "test", -1))
    for i in range(N_CAL_SITES):
        rows.append((f"CAL{i:03d}", ["ENF", "GRA", "DBF"][i % 3], rng.uniform(-40, 60), rng.uniform(-120, 150),
                     "train", i % N_FOLDS, "train", i % N_FOLDS))
    return pd.DataFrame(rows, columns=["site_id", "igbp", "tower_lat", "tower_lon", "split_spatial",
                                       "fold_spatial", "split_TA40", "fold_TA40"])


def _pred_block(rng, sid, dates, sd, bias):
    mu = rng.normal(size=len(dates)) * 2 + 3
    y = mu + bias + sd * rng.normal(size=len(dates))
    return mu, y


def make_preds(sites, seed=0, scale=1.0):
    """Rows per fit: calib rows (fold k sites, predicted by fit k), test_fold rows (test sites, fit k), test rows (full)."""
    rng = np.random.default_rng(seed)
    rows = []
    test_sites = [s for s in sites["site_id"] if s in TEST_IDS]
    cal = sites[sites["site_id"].str.startswith("CAL")]
    # truth for every site, fixed across fits; predictions = truth mean + fit-specific wobble
    truth = {}
    for sid in sites["site_id"]:
        n = int(rng.integers(40, 120))
        dates = pd.date_range("2019-01-01", periods=n) + pd.to_timedelta(int(rng.integers(0, 200)), unit="D")
        sd = float(np.exp(rng.normal(0, 0.4))) * scale
        bias = rng.normal() * 0.5 * scale
        mu = rng.normal(size=n) * 2 + 3
        y = mu + bias + sd * rng.normal(size=n)
        truth[sid] = (dates, mu, y, sd)

    def pred(sid, wob):
        dates, mu, y, sd = truth[sid]
        m = mu + wob * rng.normal(size=len(mu)) * 0.3 * scale
        return pd.DataFrame({
            "site_id": sid, "date": dates, "y": y, "xgb_mean": m,
            "lgb_q05": m - 1.645 * sd * 0.9, "lgb_q95": m + 1.645 * sd * 0.9,
            "qrf_q05": m - 1.3 * sd, "qrf_q50": m, "qrf_q95": m + 1.3 * sd})

    for k in range(N_FOLDS):
        for sid in cal.loc[cal["fold_spatial"] == k, "site_id"]:
            d = pred(sid, 1.0); d["role"] = "calib"; d["fit"] = str(k); rows.append(d)
        for sid in test_sites:
            d = pred(sid, 1.0); d["role"] = "test_fold"; d["fit"] = str(k); rows.append(d)
    for sid in test_sites:
        d = pred(sid, 0.5); d["role"] = "test"; d["fit"] = "full"; rows.append(d)
    cols = ["site_id", "date", "y", "role", "fit", "xgb_mean", "lgb_q05", "lgb_q95", "qrf_q05", "qrf_q50", "qrf_q95"]
    return pd.concat(rows, ignore_index=True)[cols]


def write_all(out_dir, seed=0):
    out = Path(out_dir)
    sites = make_sites(seed)
    (out / "daily").mkdir(parents=True, exist_ok=True)
    sites.to_csv(out / "daily/sites.csv", index=False)
    for i, (scen, tgt) in enumerate(ev.CELLS):
        cell = f"{scen}_{tgt}"
        preds = make_preds(sites, seed + 1 + i, scale=1.0 + 0.5 * (i % 2))
        d2 = out / "stage02" / cell
        d2.mkdir(parents=True, exist_ok=True)
        preds.to_parquet(d2 / "preds.parquet", index=False)
        (d2 / "manifest.json").write_text(json.dumps({"dry": True, "fake_quantile_models": True, "synthetic": True}))
        merged = preds.merge(sites[["site_id", "igbp"]], on="site_id")
        calib = merged[merged["role"] == "calib"].reset_index(drop=True)
        test = merged[merged["role"] == "test"].reset_index(drop=True)
        iv, _ = ev.build_arms(calib, test)
        ps = ev.per_site_all(iv)
        summ = ev.summary_table(iv, ps, n_boot=50, seed=0)
        d3 = out / "stage03" / cell
        d3.mkdir(parents=True, exist_ok=True)
        summ.to_csv(d3 / "summary.csv", index=False)
    return out


if __name__ == "__main__":
    write_all(sys.argv[1])
    print("fixture written to", sys.argv[1])
