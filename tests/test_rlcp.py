import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

from fluxcp import conformal as cf  # noqa: E402
from fluxcp import controls as ct  # noqa: E402
from fluxcp import rlcp  # noqa: E402
import test_controls as tc  # noqa: E402  (reuses its fixtures)


def test_i_infinite_bandwidth_with_U_one_is_site_equal():
    rng = np.random.default_rng(21)
    calib, test, sites = tc._geo_setup(rng)
    iv_lo = {}
    for score, mk in (("residual", lambda c, g: cf.calibrate(cf.residual_scores(c["y"], c["xgb_mean"]), g, 0.10, "site_equal")),
                      ("cqr_qrf", None)):
        lo, hi, info = rlcp.rlcp_intervals(calib, test, sites, 0.10, score, h=np.inf, seed=3, force_U=1.0)
        assert info["n_fallback"] == 0
        if score == "residual":
            q = mk(calib, calib["site_id"].to_numpy())
            np.testing.assert_array_equal(hi, test["xgb_mean"].to_numpy(float) + q)
            np.testing.assert_array_equal(lo, test["xgb_mean"].to_numpy(float) - q)
        else:
            clo, chi = ct._raw("qrf_q05", "qrf_q95", calib)
            q = cf.calibrate(cf.cqr_scores(calib["y"], clo, chi), calib["site_id"].to_numpy(), 0.10, "site_equal")
            tlo, thi = ct._raw("qrf_q05", "qrf_q95", test)
            np.testing.assert_array_equal(hi, thi + q)
            np.testing.assert_array_equal(lo, tlo - q)
    # a huge finite h behaves the same (ratios, no overflow)
    lo2, hi2, _ = rlcp.rlcp_intervals(calib, test, sites, 0.10, "residual", h=1e15, seed=3, force_U=1.0)
    np.testing.assert_allclose(hi2, rlcp.rlcp_intervals(calib, test, sites, 0.10, "residual", h=np.inf, seed=3, force_U=1.0)[1], atol=1e-12)


def _sim_cov(n_tow, h, n_rep, n_day=20, seed=5):
    rng = np.random.default_rng(seed)
    covs = []
    for rep in range(n_rep):
        lat, lon = rng.uniform(30, 50, n_tow), rng.uniform(-120, -80, n_tow)
        sid = np.array([f"s{i:03d}" for i in range(n_tow)])
        y = rng.standard_normal((n_tow, n_day))
        calib = pd.DataFrame({"site_id": np.repeat(sid[:-1], n_day), "y": y[:-1].ravel(), "xgb_mean": 0.0})
        test = pd.DataFrame({"site_id": sid[-1], "y": y[-1], "xgb_mean": 0.0})
        sites = pd.DataFrame({"site_id": sid, "tower_lat": lat, "tower_lon": lon})
        lo, hi, _ = rlcp.rlcp_intervals(calib, test, sites, 0.10, "residual", h=h, seed=rep)
        covs.append(np.mean((test["y"] >= lo) & (test["y"] <= hi)))
    return float(np.mean(covs))


def test_ii_simulation_matches_analytic_expectation_of_the_registered_masses():
    # 30 exchangeable calibration towers x 20 iid days, 2000 replications. With equal masses (h = inf) the tower-level rule
    # puts the test tower's whole mass 1/(K+1) at one point, so E[level] = 0.9 (K+1)/K - 0.5/K = 0.9133 at K = 30.
    m = _sim_cov(31, np.inf, 2000)
    print("test (ii) h=inf coverage", m, "analytic 0.9133")
    assert abs(m - (0.9 * 31 / 30 - 0.5 / 30)) < 0.006


@pytest.mark.xfail(strict=True, reason="known answer (ii): the literal tower-level masses give about 0.919 "
                   "at K=30 towers (0.904 at K=150), outside 0.90 +/- 0.015; see the build report")
def test_ii_registered_band_30_towers():
    m = _sim_cov(31, 1500.0, 2000)
    print("test (ii) registered band, h=1500 coverage", m)
    assert 0.885 <= m <= 0.915, m


def test_iii_width_matched_hits_target_and_ignores_responses():
    rng = np.random.default_rng(22)
    calib, test, sites = tc._geo_setup(rng)
    for score in ("residual", "cqr_qrf"):
        lo, hi, _ = rlcp.rlcp_intervals(calib, test, sites, 0.10, score, h=1500.0, seed=0)
        t = test[["site_id", "y"]].copy()
        t["lo_g"], t["hi_g"] = lo, hi
        target = float(ct.per_site_arm(t, "g")["mean_width"].mean())
        wl, wh, c = rlcp.width_matched(test, target, score)
        t["lo_w"], t["hi_w"] = wl, wh
        got = float(ct.per_site_arm(t, "w")["mean_width"].mean())
        assert abs(got - target) <= 1e-9
        t2 = test.copy()
        t2["y"] = t2["y"] + 100.0  # responses must not matter
        wl2, wh2, c2 = rlcp.width_matched(t2, target, score)
        assert c2 == c and np.array_equal(wl, wl2) and np.array_equal(wh, wh2)
    # zero target and a target far above the raw width
    wl, wh, c = rlcp.width_matched(test, 0.0, "residual")
    assert np.allclose(wh - wl, 0.0)
    wl, wh, c = rlcp.width_matched(test, 1e4, "cqr_qrf")
    t = test[["site_id", "y"]].copy()
    t["lo_w"], t["hi_w"] = wl, wh
    assert abs(float(ct.per_site_arm(t, "w")["mean_width"].mean()) - 1e4) <= 1e-9


def test_iv_seed_determinism_and_seed_sensitivity():
    rng = np.random.default_rng(23)
    calib, test, sites = tc._geo_setup(rng)
    a = rlcp.rlcp_intervals(calib, test, sites, 0.10, "residual", h=800.0, seed=7)
    b = rlcp.rlcp_intervals(calib, test, sites, 0.10, "residual", h=800.0, seed=7)
    c = rlcp.rlcp_intervals(calib, test, sites, 0.10, "residual", h=800.0, seed=8)
    np.testing.assert_array_equal(a[0], b[0])
    np.testing.assert_array_equal(a[1], b[1])
    assert a[2]["U"] == b[2]["U"] and a[2]["U"] != c[2]["U"]
    # draw order: sorted site_id, so reordering the test rows does not change any tower's draw
    perm = test.sample(frac=1.0, random_state=1)
    d = rlcp.rlcp_intervals(calib, perm.reset_index(drop=True), sites, 0.10, "residual", h=800.0, seed=7)
    assert d[2]["U"] == a[2]["U"] and d[2]["q_by_tower"] == a[2]["q_by_tower"]


def test_v_kish_bandwidth_hits_target_and_fallback_counted():
    rng = np.random.default_rng(24)
    xyz = rlcp.sphere_xyz(rng.uniform(-50, 60, 120), rng.uniform(-120, 150, 120))
    assert np.allclose(np.linalg.norm(xyz, axis=1), 6371.0)
    d2 = ((xyz[:, None] - xyz[None]) ** 2).sum(2)
    hs = {}
    for e in (10, 20, 40):
        hs[e] = rlcp.kish_bandwidth(xyz, e)
        assert abs(rlcp._median_ess(d2, hs[e]) - e) < 1e-6
    assert hs[10] < hs[20] < hs[40]
    # tiny h -> level unreachable for some towers -> fallback counted and finite
    calib, test, sites = tc._geo_setup(np.random.default_rng(25))
    lo, hi, info = rlcp.rlcp_intervals(calib, test, sites, 0.10, "residual", h=1.0, seed=0)
    # w_t ~ 1: the level 0.9 - (1 - U) is unreachable unless U <= 0.1, so most towers fall back (counted), all finite
    assert info["n_fallback"] == sum(1 for u in info["U"].values() if u > 0.1) >= 1 and np.isfinite(hi).all()


def _env(tmp, out, task, n_boot="40"):
    return dict(os.environ, FC_ROOT=str(ROOT), FC_DAILY=str(tmp / "daily"), FC_ALLOW_DRY="1", FC_IN_ROOT=str(tmp / "stage02"),
                FC_STAGE03_ROOT=str(tmp / "stage03"), FC_OUT_ROOT=str(out), FC_TASK=str(task), FC_N_BOOT=n_boot)


def test_vi_stage_and_reader_on_fixture(tmp_path):
    import fixtures_03b as fx
    fx.write_all(tmp_path)
    for t in range(4):  # the stand-in for runs/stage03c: stage 03b's own code on the fixture, same n_boot
        r = subprocess.run([sys.executable, str(ROOT / "stages/03b_controls.py")], env=_env(tmp_path, tmp_path / "c", t),
                           capture_output=True, text=True)
        assert r.returncode == 0, r.stdout + r.stderr
        r = subprocess.run([sys.executable, str(ROOT / "stages/03d_rlcp.py")], env=_env(tmp_path, tmp_path / "d", t),
                           capture_output=True, text=True)
        assert r.returncode == 0, r.stdout + r.stderr
    d = tmp_path / "d" / "spatial_GPP"
    assert {"per_site.csv", "summary.csv", "contrasts.csv", "seeds.csv", "calib.json", "manifest.json"} <= {p.name for p in d.iterdir()}
    man = json.loads((d / "manifest.json").read_text())
    assert "exchangeable" in man["caveat"] and "stages/03d_rlcp.py" in man["code_md5"]
    summ = pd.read_csv(d / "summary.csv")
    assert {"mean_deficit", "share_below_080", "p10_site_coverage"} <= set(summ["metric"])
    seeds = pd.read_csv(d / "seeds.csv")
    assert len(seeds) == 40 and set(seeds["arm"]) == {"A8r", "A8qr"}
    ctr = pd.read_csv(d / "contrasts.csv")
    assert {"mean_deficit", "p10_site_coverage", "share_below_080", "coverage"} <= set(ctr["column"])
    # registered seed 0 equals the A8r row
    ps = pd.read_csv(d / "per_site.csv")
    assert abs(seeds[(seeds.arm == "A8r") & (seeds.seed == 0)]["site_weighted_coverage"].iloc[0]
               - ps[ps.arm == "A8r"]["coverage"].mean()) < 1e-12

    env = dict(os.environ, FC_ROOT=str(ROOT), FC_ALLOW_DRY="1", FC_RUN_ROOT=str(tmp_path / "d"), FC_REPRO_ROOT=str(tmp_path / "c"))
    r = subprocess.run([sys.executable, str(ROOT / "stages/03d_read.py")], env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    for tag in ("REPRO max abs diff 0.00e+00", "-> PASS", "E1[A8r vs A8r_wm]", "E2 ", "E3 ", "E4 ", "E5 "):
        assert tag in r.stdout, tag
    # planted 1e-6 change in a reproduced row must fail REPRO with exit 1
    cs = tmp_path / "c" / "spatial_GPP" / "summary.csv"
    bad = pd.read_csv(cs)
    m = (bad.arm == "A8") & (bad.metric == "site_weighted_coverage")
    bad.loc[m, "estimate"] += 1e-6
    bad.to_csv(cs, index=False)
    r2 = subprocess.run([sys.executable, str(ROOT / "stages/03d_read.py")], env=env, capture_output=True, text=True)
    assert r2.returncode == 1 and "REPRO FAIL" in (r2.stdout + r2.stderr)
    # a missing row (row-count mismatch) also fails
    bad = bad[~m | (bad.metric != "site_weighted_coverage")]
    bad.loc[(bad.arm == "A8") & (bad.metric == "site_weighted_coverage"), "estimate"] += 0
    bad.to_csv(cs, index=False)
    r3 = subprocess.run([sys.executable, str(ROOT / "stages/03d_read.py")], env=env, capture_output=True, text=True)
    assert r3.returncode == 1 and "ROW COUNT MISMATCH" in r3.stdout

    # dry inputs without FC_ALLOW_DRY are refused
    env2 = _env(tmp_path, tmp_path / "e", 0)
    env2["FC_ALLOW_DRY"] = "0"
    r4 = subprocess.run([sys.executable, str(ROOT / "stages/03d_rlcp.py")], env=env2, capture_output=True, text=True)
    assert r4.returncode != 0 and "REFUSE" in (r4.stdout + r4.stderr) and not (tmp_path / "e").exists()
