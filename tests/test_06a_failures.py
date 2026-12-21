"""Unit tests for stage 06a (, A0/A1/A3): fluxcp.failstruct and the stage in DRY mode. Synthetic data only."""
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from fluxcp import failstruct as fs

ROOT = Path(__file__).resolve().parents[1]
Z = 1.6448536269514722  # N(0,1) 95th percentile: [-Z, Z] is an exact 90% interval for a standard normal


def make_days(sds, n=300, bias=0.0, half=Z, seed=0, shift=None):
    """Towers with truth ~ N(bias, sd) against the fixed interval [-half, half]; returns (day table, per-day centre)."""
    rng = np.random.default_rng(seed)
    parts = []
    for i, sd in enumerate(sds):
        y = bias + sd * rng.standard_normal(n)
        parts.append(pd.DataFrame({"site_id": f"S{i:03d}", "date": pd.date_range("2015-01-01", periods=n), "y": y,
                                   "lo": -half, "hi": half}))
    d = pd.concat(parts, ignore_index=True)
    return d, np.zeros(len(d))


def test_a_calibrated_towers_sit_on_the_floor():
    d, _ = make_days([1.0] * 40, n=300, seed=1)
    t = fs.noise_floor_towers(d, n_sim=400, seed=0)
    s = fs.noise_floor_summary(t)
    assert abs(s["obs_D"] - s["floor_D_ind"]) < 0.004, s
    assert s["floor_D_ind"] < 0.015
    # the independent floor is the exact binomial expectation, to simulation error
    assert 0.004 < s["floor_D_ind"] < 0.010


def test_b_planted_undercovered_towers():
    sds = [1.0] * 45 + [2.2] * 5
    d, _ = make_days(sds, n=300, seed=2)
    tc = fs.tower_coverage(d)
    cmap = {s: (0 if s >= "S045" else 1 + i) for i, s in enumerate(tc["site_id"])}
    r = fs.failure_distribution(tc, cmap)
    base, _ = make_days([1.0] * 45, n=300, seed=2)
    d_base = fs.deficit_excess(fs.tower_coverage(base)["coverage"])[0]
    assert r["D"] > d_base + 0.03
    dfc = np.maximum(0, 0.9 - tc["coverage"].to_numpy())
    # the 5 planted towers are the worst 10% of 50 and carry their exact share of D
    assert abs(r["D_share_worst10"] - dfc[45:].sum() / dfc.sum()) < 1e-12 and r["D_share_worst10"] > 0.8
    # removing the worst tower and the worst cluster (the 5 planted) lowers D by exactly the planted mass
    assert abs(r["D_without_worst_tower"] - (dfc.sum() - dfc.max()) / 49) < 1e-12
    assert r["worst_cluster_n_towers"] == 5
    assert abs(r["D_without_worst_cluster"] - dfc[:45].mean()) < 1e-12
    assert r["D_without_worst_cluster"] < r["D"] / 3
    assert r["share_lt70"] == 0.1 and r["share_lt80"] == 0.1


def test_c_direction_one_sided_versus_two_sided():
    d1, c1 = make_days([1.0] * 12, n=400, bias=1.2, seed=3)
    s1 = fs.direction_summary(fs.direction_towers(d1, c1))
    assert s1["n_below80"] == 12 and s1["share_below80_one_sided"] == 1.0 and s1["n_below80_upper_tail"] == 12
    assert s1["mean_p_plus"] > 0.25 and s1["mean_p_minus"] < 0.02 and s1["median_signed_resid"] > 0
    d2, c2 = make_days([1.0] * 12, n=400, half=0.8, seed=4)
    t2 = fs.direction_towers(d2, c2)
    s2 = fs.direction_summary(t2)
    assert s2["n_below80"] == 12 and s2["share_below80_one_sided"] == 0.0
    assert abs(s2["mean_p_minus"] - s2["mean_p_plus"]) < 0.03
    assert (t2["one_sided_share"] < 0.75).all() and abs(s2["median_signed_resid"]) < 0.05
    # lower-tail bias is classified lower
    d3, c3 = make_days([1.0] * 6, n=400, bias=-1.2, seed=5)
    s3 = fs.direction_summary(fs.direction_towers(d3, c3))
    assert s3["n_below80_lower_tail"] == 6 and s3["median_signed_resid"] < 0


def test_d_identity_mean_coverage():
    rng = np.random.default_rng(6)
    cov = rng.uniform(0.4, 1.0, 83)
    D, E = fs.deficit_excess(cov)
    assert abs(cov.mean() - (0.9 + E - D)) < 1e-12
    tc = pd.DataFrame({"site_id": [f"S{i}" for i in range(83)], "coverage": cov})
    r = fs.failure_distribution(tc, {s: i // 4 for i, s in enumerate(tc["site_id"])})
    assert r["identity_abs_err"] < 1e-12 and abs(r["D"] - D) < 1e-15 and abs(r["E"] - E) < 1e-15


def test_e_autocorrelated_misses_raise_the_markov_floor():
    rng = np.random.default_rng(7)
    rho, p = 0.5, 0.1
    p11, p01, _ = fs.markov_params(rho, p)
    n, parts = 300, []
    for i in range(6):
        m = np.empty(n, bool)
        m[0] = rng.random() < p
        for t in range(1, n):
            m[t] = rng.random() < (p11 if m[t - 1] else p01)
        parts.append(pd.DataFrame({"site_id": f"S{i}", "date": pd.date_range("2016-01-01", periods=n),
                                   "y": np.where(m, 10.0, 0.0), "lo": -1.0, "hi": 1.0}))
    t = fs.noise_floor_towers(pd.concat(parts), n_sim=300, seed=0)
    assert t["rho"].mean() > 0.25
    assert t["floor_def_markov"].mean() > 1.3 * t["floor_def_ind"].mean()
    # independent misses leave the two floors equal to simulation error
    d, _ = make_days([1.0] * 6, n=300, seed=8)
    t0 = fs.noise_floor_towers(d, n_sim=300, seed=0)
    assert abs(t0["rho"].mean()) < 0.15
    assert t0["floor_def_markov"].mean() < 1.3 * t0["floor_def_ind"].mean()


def test_lag1_uses_consecutive_dates_only():
    m = np.array([1, 1, 1, 0, 0, 0] * 8, bool)
    dates = pd.date_range("2020-01-01", periods=len(m))
    assert fs.lag1_miss_autocorr(m, dates) > 0.3
    gap = dates[0] + pd.to_timedelta(np.arange(len(m)) * 2, unit="D")  # no consecutive pairs
    assert fs.lag1_miss_autocorr(m, gap) == 0.0


def test_empty_interval_never_covered_and_other_class():
    d = pd.DataFrame({"site_id": "A", "date": pd.date_range("2020-01-01", periods=4), "y": [0.0, 0.0, 0.0, 5.0],
                      "lo": [-1.0, 1.0, -1.0, -1.0], "hi": [1.0, -1.0, 1.0, 1.0]})
    d["empty"] = [False, False, True, False]
    cov, lower, upper, other = fs.day_flags(d)
    assert cov.tolist() == [True, False, False, False]
    assert upper.tolist() == [False, False, False, True] and other.tolist() == [False, True, True, False]


def test_productive_contrast_detects_planted_gap():
    rng = np.random.default_rng(9)
    parts, cen = [], []
    for i in range(30):
        n = 400
        c = rng.uniform(0, 10, n)
        top = c >= np.quantile(c, 0.75)
        y = np.where(top, 2.5 * rng.standard_normal(n), rng.standard_normal(n))  # wider noise on productive days
        parts.append(pd.DataFrame({"site_id": f"S{i:02d}", "date": pd.date_range("2015-01-01", periods=n), "y": y, "lo": -Z, "hi": Z}))
        cen.append(c)
    d, c = pd.concat(parts, ignore_index=True), np.concatenate(cen)
    r = fs.productive_summary(fs.productive_towers(d, c), n_boot=500, seed=0)
    assert r["diff"] < -0.15 and r["ci_hi"] < 0 and r["n_towers"] == 30
    assert abs(r["mean_cov_other"] - 0.9) < 0.03


def test_stage_dry_run(tmp_path):
    # Drop every FC_* variable inherited from a job (e.g. FC_OUT_ROOT), so the stage writes only under tmp_path.
    base = {k: v for k, v in os.environ.items() if not k.startswith("FC_")}
    env = dict(base, FC_DRY="1", FC_ROOT=str(tmp_path), FC_N_SIM="30", FC_N_BOOT="100", PYTHONPATH=str(ROOT / "src"))
    r = subprocess.run([sys.executable, str(ROOT / "stages" / "06a_failures.py")], env=env, capture_output=True, text=True, timeout=50)
    assert r.returncode == 0, r.stdout[-1500:] + r.stderr[-1500:]
    out = tmp_path / "runs" / "stage06_dry"
    for cell in ("spatial_GPP", "spatial_ET", "TA40_GPP", "TA40_ET", "cb_GPP"):
        for f in ("a0_floor.csv", "a1_distribution.csv", "a3_direction_towers.csv", "a3_productive.csv"):
            assert (out / cell / f).exists(), (cell, f)
    a1 = pd.read_csv(out / "spatial_GPP" / "a1_distribution.csv")
    assert (a1["identity_abs_err"] < 1e-12).all() and set(a1["arm"]) == {"A9", "A4"}
    assert set(pd.read_csv(out / "spatial_GPP" / "a3_direction_summary.csv")["arm"]) == {"A9", "A4", "LOTO"}
    assert set(pd.read_csv(out / "cb_GPP" / "a1_distribution.csv")["arm"]) == {"G0", "rule", "wm"}
    # refuses to overwrite
    r2 = subprocess.run([sys.executable, str(ROOT / "stages" / "06a_failures.py")], env=env, capture_output=True, text=True, timeout=50)
    assert r2.returncode == 1 and "refusing to overwrite" in r2.stdout
    r3 = subprocess.run([sys.executable, str(ROOT / "stages" / "06a_read.py"), str(out)], env=env, capture_output=True, text=True, timeout=30)
    assert r3.returncode == 0 and "A0 noise floor" in r3.stdout
