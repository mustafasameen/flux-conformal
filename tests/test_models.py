import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from fluxcp import models  # noqa: E402

FEATS = ["TA", "VPD", "SW_IN", "SW_IN_POT", "SW_IN_POT_daily", "dSW_IN_POT", "dSW_IN_POT_daily", "LST_Day",
         "LST_Night", "EVI", "NIRv", "NDWI_SWIR2"]
IGBPS = ["ENF", "GRA", "CRO"]
PFTS = ["PFT_" + c for c in ["ENF", "GRA", "CRO", "DBF"]]
N_SITES, N_DAYS = 24, 150


def _make(tmp_path):
    rng = np.random.default_rng(0)
    sites, frames = [], []
    for i in range(N_SITES):
        sid, igbp = f"S{i:02d}", IGBPS[i % 3]
        sites.append({"site_id": sid, "igbp": igbp, "tower_lat": 30.0 + i, "tower_lon": -80.0, "n_days": N_DAYS})
        dates = pd.date_range("2018-01-01", periods=N_DAYS)
        d = pd.DataFrame({"site_id": sid, "date": dates})
        d["year"], d["month"], d["doy"] = d.date.dt.year, d.date.dt.month, d.date.dt.dayofyear
        for f in FEATS:
            d[f] = rng.normal(size=N_DAYS)
        site_eff = rng.normal(scale=0.5)
        for t in ["GPP", "ET", "NEE"]:
            d[t] = 2 * d["TA"] + d["EVI"] + IGBPS.index(igbp) + site_eff + rng.normal(scale=0.3, size=N_DAYS)
            d["valid_" + t] = rng.random(N_DAYS) > 0.2
            d.loc[~d["valid_" + t], t] = np.nan
        d["n_measured_hours"] = 20
        for c in PFTS:
            d[c] = int(c == "PFT_" + igbp)
        d["igbp"] = igbp
        frames.append(d)
    s = pd.DataFrame(sites)
    # spatial: sites 0-3 test, 4-7 val, rest train; TA40: sites 20-23 test. folds 0..9 over the rest.
    for scen, test_ids in [("spatial", range(0, 4)), ("TA40", range(20, 24))]:
        split = np.full(N_SITES, "train", dtype=object)
        split[list(test_ids)] = "test"
        fold = np.full(N_SITES, -1)
        rest = [i for i in range(N_SITES) if split[i] != "test"]
        for j, i in enumerate(rest):
            fold[i] = j % 10
        s["split_" + scen] = split
        s["fold_" + scen] = fold
    d = tmp_path / "daily"
    d.mkdir()
    pd.concat(frames, ignore_index=True).to_parquet(d / "daily.parquet", index=False)
    s.to_csv(d / "sites.csv", index=False)
    (d / "manifest.json").write_text(json.dumps({"feature_columns": sorted(FEATS)}))
    return d, s


def _run(tmp_path, daily, task=0, extra=None):
    env = dict(os.environ, FC_DRY="1", FC_DAILY=str(daily), FC_OUT_ROOT=str(tmp_path / "out"),
               FC_CONFIG=str(ROOT / "configs/stage02.yaml"), FC_N_THREADS="2", FC_TASK=str(task),
               FC_FAKE_QUANTILE_MODELS="1", FC_ROOT=str(ROOT))
    env.update(extra or {})
    return subprocess.run([sys.executable, str(ROOT / "stages/02_models.py")], env=env, capture_output=True,
                          text=True, timeout=120)


def test_feature_selection_and_leakage_assertion():
    cols = ["site_id", "date", "GPP", "valid_GPP"] + FEATS + PFTS[::-1]
    feats = models.select_features(sorted(FEATS), cols)
    assert feats == sorted(FEATS) + sorted(PFTS)
    with pytest.raises(ValueError, match="GPP"):
        models.select_features(sorted(FEATS) + ["GPP"], cols + ["x"])
    with pytest.raises(ValueError, match="valid_ET"):
        models.check_features(feats + ["valid_ET"])
    with pytest.raises(ValueError, match="site_id"):
        models.check_features(feats + ["site_id"])


@pytest.mark.parametrize("scen", ["spatial", "TA40"])
def test_fold_plan_no_leakage(tmp_path, scen):
    _, s = _make(tmp_path)
    plan = models.fold_plan(s, scen)
    assert [p["fit"] for p in plan] == [str(k) for k in range(10)] + ["full"]
    col = "split_" + scen
    test = set(s.loc[s[col] == "test", "site_id"])
    assert len(test) == 4
    covered = set()
    for p in plan:
        assert not set(p["train_sites"]) & set(p["calib_sites"])
        assert not set(p["train_sites"]) & test
        assert set(p["test_sites"]) == test
        covered |= set(p["calib_sites"])
    assert covered == set(s["site_id"]) - test
    assert plan[-1]["calib_sites"] == []
    bad = dict(plan[0], train_sites=plan[0]["train_sites"] + plan[0]["calib_sites"][:1])
    with pytest.raises(AssertionError):
        models.check_plan(bad)


def test_end_to_end_resume_and_sanity(tmp_path):
    daily, s = _make(tmp_path)
    r = _run(tmp_path, daily, task=0)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "FAKE_QUANTILE_MODELS=1" in r.stdout
    sanity = [ln for ln in r.stdout.splitlines() if ln.startswith("SANITY spatial GPP oof_rmse_xgb=")]
    assert len(sanity) == 1 and "oof_rmse_clim=" in sanity[0] and "ratio=" in sanity[0]
    assert "lgb_cross_rate=" in sanity[0] and "qrf_cross_rate=" in sanity[0]
    out = tmp_path / "out" / "spatial_GPP"
    for k in ["0", "1", "full"]:
        assert (out / f"fit_{k}.parquet").exists()
        side = json.loads((out / f"fit_{k}.json").read_text())
        assert side["complete"] is True and set(side) >= {"config_sha256", "n_train_rows", "n_train_sites", "seconds"}
    assert not (out / "fit_2.parquet").exists()
    p = pd.read_parquet(out / "preds.parquet")
    assert list(p.columns) == ["site_id", "date", "y", "role", "fit"] + models.PRED_COLS
    assert set(p["role"]) == {"calib", "test_fold", "test"}
    assert set(p.loc[p["fit"] == "full", "role"]) == {"test"}
    test_sites = set(s.loc[s["split_spatial"] == "test", "site_id"])
    assert set(p.loc[p["role"] != "calib", "site_id"]) == test_sites
    assert not set(p.loc[p["role"] == "calib", "site_id"]) & test_sites
    assert p["y"].notna().all()
    man = json.loads((out / "manifest.json").read_text())
    assert man["sites_per_role"]["test"] == 4 and man["config_sha256"] and man["models_py_sha256"]
    assert set(man["versions"]) >= {"xgboost", "lightgbm", "quantile-forest", "scikit-learn", "numpy", "pandas"}
    assert len(man["features"]) == 12 + 4
    mt = {k: (out / f"fit_{k}.parquet").stat().st_mtime_ns for k in ["0", "1", "full"]}
    r2 = _run(tmp_path, daily, task=0)
    assert r2.returncode == 0, r2.stdout + r2.stderr
    assert r2.stdout.count("SKIP fit_") == 3
    assert mt == {k: (out / f"fit_{k}.parquet").stat().st_mtime_ns for k in ["0", "1", "full"]}
    assert [ln for ln in r2.stdout.splitlines() if ln.startswith("SANITY")] == sanity
    # a change to the daily tables invalidates the cache, so every fit reruns
    d = pd.read_parquet(daily / "daily.parquet")
    d.loc[d.index[0], "GPP"] = d.loc[d.index[0], "GPP"] + 1.0
    d.to_parquet(daily / "daily.parquet", index=False)
    r3 = _run(tmp_path, daily, task=0)
    assert r3.returncode == 0, r3.stdout + r3.stderr
    assert r3.stdout.count("SKIP fit_") == 0 and r3.stdout.count("DONE fit_") == 3
