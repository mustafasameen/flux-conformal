import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from fluxcp import data  # noqa: E402

BENCH = Path(os.environ.get("FC_BENCH_REPO", str(ROOT / "external" / "FLUXtrapolation")))
SAMPLE = Path(os.environ.get("FC_SAMPLE_CSV", str(ROOT / "data" / "raw" / "sites" / "US-SP1.csv")))


def _hourly(n_measured, day="2020-06-01", value=1.0):
    t = pd.date_range(day, periods=24, freq="h")
    q = np.zeros(24, bool)
    q[:n_measured] = True
    return pd.DataFrame({"time": t, "GPP": value + np.arange(24), "qc_mask": q})


def _daily(df):
    d = df.copy()
    d["date"] = d["time"].dt.floor("D")
    return data.aggregate_targets(d, targets=["GPP"])


def test_threshold_11_vs_12():
    assert not _daily(_hourly(11)).loc[pd.Timestamp("2020-06-01"), "valid_GPP"]
    r = _daily(_hourly(12))
    assert r.loc[pd.Timestamp("2020-06-01"), "valid_GPP"]
    # mean over ALL hours (gap-filled included): 1..24 -> 12.5
    assert r.loc[pd.Timestamp("2020-06-01"), "GPP"] == pytest.approx(12.5)
    assert np.isnan(_daily(_hourly(11)).loc[pd.Timestamp("2020-06-01"), "GPP"])


def _bench_agg():
    sys.path.insert(0, str(BENCH))
    try:
        from utils.aggregation import aggregate_daily
    except Exception as e:  # pragma: no cover
        pytest.skip(f"benchmark aggregation not importable: {e}")
    return aggregate_daily


def _compare(hourly, col):
    agg = _bench_agg()
    d = hourly.copy()
    d["env"] = "S"
    bench = agg(pd.DataFrame({"time": d["time"], "env": d["env"], "y_true": d[col],
                              "y_pred": 0.0}), mask=d["qc_mask"].values, min_contribution=12)
    bench = bench.set_index(pd.to_datetime(bench["time"]))
    d["date"] = d["time"].dt.floor("D")
    ours = data.aggregate_targets(d, targets=[col])
    assert len(bench) == len(ours)
    ours_val = ours[col].reindex(bench.index)
    np.testing.assert_array_equal(ours_val.isna().values, bench["y_true"].isna().values)
    np.testing.assert_allclose(ours_val.dropna().values, bench["y_true"].dropna().values, rtol=0, atol=0)
    np.testing.assert_array_equal(ours["valid_" + col].reindex(bench.index).values,
                                  bench["y_true"].notna().values)


def test_equivalence_synthetic():
    rng = np.random.default_rng(1)
    frames = []
    for i, n in enumerate([0, 5, 11, 12, 13, 24]):
        f = _hourly(n, day=f"2020-06-{i+1:02d}")
        f["GPP"] = rng.normal(size=24)
        frames.append(f)
    h = pd.concat(frames, ignore_index=True)
    h.loc[3, "GPP"] = np.nan  # a NaN target hour is skipped by the mean
    _compare(h, "GPP")


@pytest.mark.skipif(not SAMPLE.exists(), reason="local US-SP1 sample absent")
def test_equivalence_us_sp1():
    h = pd.read_csv(SAMPLE, usecols=["time", "GPP", "qc_mask"])
    h["time"] = pd.to_datetime(h["time"])
    h["qc_mask"] = h["qc_mask"].astype(str).str.lower() == "true"
    _compare(h, "GPP")


def test_igbp_from_onehots():
    oh = pd.DataFrame({"PFT_ENF": [True] * 5, "PFT_GRA": [False] * 5, "PFT_CRO": [False] * 5})
    assert data.igbp_from_onehots(oh) == ("ENF", None)
    bad = pd.DataFrame({"PFT_ENF": [True] * 5, "PFT_GRA": [True] * 5, "PFT_CRO": [False] * 5})
    with pytest.raises(AssertionError):
        data.igbp_from_onehots(bad)
    igbp, prob = data.igbp_from_onehots(bad, strict=False)
    assert igbp in {"ENF", "GRA"} and "n_true_pft=2" in prob
    varying = pd.DataFrame({"PFT_ENF": [True, True, False], "PFT_GRA": [False, False, True]})
    with pytest.raises(AssertionError):
        data.igbp_from_onehots(varying)
    assert data.igbp_from_onehots(varying, strict=False)[0] == "ENF"


@pytest.mark.skipif(not (BENCH / "dataloader.py").exists(), reason="FLUXtrapolation clone absent (set FC_BENCH_REPO)")
def test_ast_constants():
    test_g, val_g, nonfeat = data.parse_benchmark_constants(BENCH)
    assert len(test_g["TA40"]) == 40
    assert {"US-SP1", "US-ONA", "US-xDS"} <= set(test_g["TA40"])
    assert "GPP" in nonfeat and "time" in nonfeat


def test_folds():
    ids = [f"S{i:03d}" for i in range(57)] + ["US-SP1", "US-ONA"]
    split = data.assign_split(ids, ["US-SP1", "US-ONA", "S001"], ["S002", "S003"])
    f1 = data.assign_folds(ids, split, seed=0)
    f2 = data.assign_folds(list(reversed(ids)), split, seed=0)
    assert f1 == f2
    assert all(f1[s] == -1 for s in ids if split[s] == "test")
    assert all(0 <= f1[s] < 10 for s in ids if split[s] != "test")
    assert set(f1.values()) - {-1} == set(range(10))
    assert f1 == data.assign_folds(ids, split, seed=0)


@pytest.mark.skipif(not SAMPLE.exists(), reason="local US-SP1 sample absent")
def test_end_to_end_dry_run(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    os.symlink(SAMPLE, raw / "US-SP1.csv")
    out = tmp_path / "out"
    env = dict(os.environ, FC_RAW=str(raw), FC_OUT=str(out), FC_BENCH_REPO=str(BENCH),
               FC_DRY="1", FC_N_WORKERS="1", FC_ROOT=str(tmp_path))
    r = subprocess.run([sys.executable, str(ROOT / "stages" / "01_prepare.py")],
                       env=env, capture_output=True, text=True)
    print(r.stdout, r.stderr)
    assert r.returncode == 0, r.stderr
    assert "RESULT" in r.stdout
    for f in ["daily.parquet", "sites.csv", "manifest.json"]:
        assert (out / f).exists()
    sites = pd.read_csv(out / "sites.csv")
    row = sites[sites.site_id == "US-SP1"].iloc[0]
    assert row["split_TA40"] == "test" and row["fold_TA40"] == -1
    daily = pd.read_parquet(out / "daily.parquet")
    assert daily["site_id"].nunique() == 1 and not daily.duplicated(["site_id", "date"]).any()
    assert row["n_days"] == len(daily)
    assert (daily.loc[~daily["valid_GPP"], "GPP"].isna()).all()
    assert daily[[c for c in daily.columns if c.startswith("PFT_")]].nunique().max() == 1
    print("SP1", row.to_dict())
