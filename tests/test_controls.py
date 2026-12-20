import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from fluxcp import conformal as cf  # noqa: E402
from fluxcp import controls as ct  # noqa: E402
from fluxcp import evaluate as ev  # noqa: E402
from fluxcp import metrics as mt  # noqa: E402


def _pred_cols(df, mu, sd):
    df["xgb_mean"] = mu
    df["lgb_q05"], df["lgb_q95"] = mu - 1.5 * sd, mu + 1.5 * sd
    df["qrf_q05"], df["qrf_q95"], df["qrf_q50"] = mu - 1.2 * sd, mu + 1.2 * sd, mu
    return df


def _stage02_like(rng, n_cal_sites=24, n_folds=3, n_test_sites=5, identical=False, unequal=True, wob=0.4):
    """calib rows (fold k's own sites, fit k), test_fold rows (fit k), test rows (fit full). Unequal site/fold sizes."""
    rows = []
    cal_sites = [f"c{i:02d}" for i in range(n_cal_sites)]
    cum = np.cumsum(np.arange(n_folds, 0, -1)) / np.arange(1, n_folds + 1).sum()  # unequal fold sizes
    fold_of = {s: int(np.searchsorted(cum, (i + 0.5) / n_cal_sites)) for i, s in enumerate(cal_sites)}
    test_sites = [f"t{i:02d}" for i in range(n_test_sites)]
    tmu, ty, tdates = {}, {}, {}
    for s in test_sites:
        n = int(rng.integers(8, 20))
        tdates[s] = pd.date_range("2020-01-01", periods=n)
        tmu[s] = rng.normal(size=n)
        ty[s] = tmu[s] + rng.normal(size=n) * 0.8 + rng.normal() * 0.3

    def mk(sid, dates, mu, y, role, fit):
        d = pd.DataFrame({"site_id": sid, "date": dates, "y": y, "role": role, "fit": fit})
        return _pred_cols(d, mu, 0.9)

    for s in cal_sites:
        n = int(rng.integers(3, 15)) if unequal else 8
        dates = pd.date_range("2019-01-01", periods=n)
        mu = rng.normal(size=n)
        y = mu + rng.normal(size=n) * 0.8 + rng.normal() * 0.3
        rows.append(mk(s, dates, mu, y, "calib", str(fold_of[s])))
    for k in range(n_folds):
        for s in test_sites:
            mu = tmu[s] if identical else tmu[s] + rng.normal(size=len(tmu[s])) * wob
            rows.append(mk(s, tdates[s], mu, ty[s], "test_fold", str(k)))
    for s in test_sites:
        rows.append(mk(s, tdates[s], tmu[s], ty[s], "test", "full"))
    p = pd.concat(rows, ignore_index=True)
    sites = pd.DataFrame({"site_id": cal_sites + test_sites,
                          "igbp": [["ENF", "GRA"][i % 2] for i in range(len(cal_sites) + len(test_sites))]})
    return p, sites


def test_a_cvplus_equals_stage03_when_folds_identical():
    rng = np.random.default_rng(0)
    p, sites = _stage02_like(rng, n_cal_sites=30, n_folds=4, identical=True)
    cv = ct.cvplus(p, sites, 0.10)
    m = p.merge(sites, on="site_id")
    iv, _ = ev.build_arms(m[m.role == "calib"].reset_index(drop=True), m[m.role == "test"].reset_index(drop=True))
    for c, a in (("C4", "A4"), ("C9", "A9")):
        assert np.allclose(cv[f"lo_{c}"], iv[f"lo_{a}"], rtol=0, atol=1e-12)
        assert np.allclose(cv[f"hi_{c}"], iv[f"hi_{a}"], rtol=0, atol=1e-12)
        assert np.isfinite(cv[f"hi_{c}"]).all()


def _brute(mus, R, w, fold, alpha, lower):
    """Plain loops. mus[k] = fold-k prediction for this test point; score list R, weights w, fold id per cal row."""
    total = sum(w)
    thr = ((1 - alpha) - 1e-9) * (total + 1.0)
    if lower:
        vals = [mus[fold[i]] - R[i] for i in range(len(R))]
    else:
        vals = [mus[fold[i]] + R[i] for i in range(len(R))]
    cands = sorted(set(vals), reverse=lower)
    for t in cands:
        mass = sum(w[i] for i in range(len(R)) if (vals[i] >= t if lower else vals[i] <= t))
        if mass >= thr:
            return t
    return -np.inf if lower else np.inf


@pytest.mark.parametrize("alpha", [0.10, 0.25])
def test_b_cvplus_matches_bruteforce(alpha):
    rng = np.random.default_rng(3)
    p, sites = _stage02_like(rng, n_cal_sites=16, n_folds=4, n_test_sites=3, identical=False, wob=0.7)
    cv = ct.cvplus(p, sites, alpha)
    cal = p[p.role == "calib"]
    w = list(cf.site_equal_weights(cal["site_id"].to_numpy()))
    fold = [int(f) for f in cal["fit"]]
    assert len(set(fold)) == 4 and len(set(cal["site_id"])) == 16
    # unequal fold sizes and unequal site sizes
    assert len(set(cal.groupby("fit")["site_id"].nunique())) > 1 and len(set(cal.groupby("site_id").size())) > 3
    R = list(np.abs(cal["y"] - cal["xgb_mean"]))
    clo, chi = np.minimum(cal["qrf_q05"], cal["qrf_q95"]), np.maximum(cal["qrf_q05"], cal["qrf_q95"])
    E = list(np.maximum(clo - cal["y"], cal["y"] - chi))
    test = p[p.role == "test"].reset_index(drop=True)
    tf = p[p.role == "test_fold"]
    n_checked = 0
    for j in range(len(test)):
        s, d = test.loc[j, "site_id"], test.loc[j, "date"]
        sub = {int(r["fit"]): r for _, r in tf[(tf.site_id == s) & (tf.date == d)].iterrows()}
        mu = {k: float(sub[k]["xgb_mean"]) for k in sub}
        lo_ = {k: float(sub[k]["qrf_q05"]) for k in sub}
        hi_ = {k: float(sub[k]["qrf_q95"]) for k in sub}
        assert np.isclose(cv.loc[j, "hi_C4"], _brute(mu, R, w, fold, alpha, False), atol=1e-12)
        assert np.isclose(cv.loc[j, "lo_C4"], _brute(mu, R, w, fold, alpha, True), atol=1e-12)
        assert np.isclose(cv.loc[j, "hi_C9"], _brute(hi_, E, w, fold, alpha, False), atol=1e-12)
        assert np.isclose(cv.loc[j, "lo_C9"], _brute(lo_, E, w, fold, alpha, True), atol=1e-12)
        n_checked += 1
    assert n_checked == len(test) > 30


def test_b2_cvplus_infinite_when_too_few_sites():
    rng = np.random.default_rng(4)
    p, sites = _stage02_like(rng, n_cal_sites=6, n_folds=2, n_test_sites=2)  # K_s = 6 < 9 at alpha = 0.10
    cv = ct.cvplus(p, sites, 0.10)
    assert np.isposinf(cv["hi_C4"]).all() and np.isneginf(cv["lo_C4"]).all()


def test_c_cluster_bootstrap_singletons_equal_site_bootstrap():
    rng = np.random.default_rng(5)
    ps = pd.DataFrame({"site_id": [f"s{i:02d}" for i in range(23)], "coverage": rng.random(23),
                       "mean_width": rng.random(23) * 5})
    cmap = {s: i for i, s in enumerate(ps["site_id"])}
    ref = mt.site_bootstrap(ps, lambda d: d["coverage"].mean(), n_boot=500, seed=0)
    got = ct.cluster_bootstrap(ps, "coverage", cmap, n_boot=500, seed=0)
    np.testing.assert_allclose(got, ref, rtol=1e-12, atol=1e-14)
    gen = ct.cluster_bootstrap_stat(ps, lambda d: d["coverage"].mean(), cmap, n_boot=500, seed=0)
    np.testing.assert_allclose(gen, ref, rtol=1e-12, atol=1e-14)
    other = ps.assign(coverage=rng.random(23))
    ref_p = mt.paired_site_bootstrap(ps, other, "coverage", n_boot=500, seed=0)
    got_p = ct.cluster_bootstrap_paired(ps, other, "coverage", cmap, n_boot=500, seed=0)
    np.testing.assert_allclose(got_p, ref_p, rtol=1e-12, atol=1e-14)
    # a real cluster structure widens the interval
    big = {s: i // 6 for i, s in enumerate(ps["site_id"])}
    corr = ps.assign(coverage=[(i // 6) * 1.0 + 0.01 * rng.random() for i in range(23)])
    _, lo, hi = ct.cluster_bootstrap(corr, "coverage", big, n_boot=500, seed=0)
    _, slo, shi = mt.site_bootstrap(corr, lambda d: d["coverage"].mean(), n_boot=500, seed=0)
    assert hi - lo > shi - slo


def test_d_a7_constant_scale_equals_a4():
    rng = np.random.default_rng(6)
    p, sites = _stage02_like(rng, n_cal_sites=20, n_folds=2, n_test_sites=4)
    m = p.merge(sites, on="site_id")
    for c in ("qrf_q05", "qrf_q95"):
        m[c] = m["xgb_mean"] + (-1.0 if c == "qrf_q05" else 1.0)  # s = 2 everywhere
    calib, test = m[m.role == "calib"].reset_index(drop=True), m[m.role == "test"].reset_index(drop=True)
    lo, hi, info = ct.a7_intervals(calib, test, 0.10)
    iv, _ = ev.build_arms(calib, test)
    np.testing.assert_allclose(lo, iv["lo_A4"], rtol=0, atol=1e-12)
    np.testing.assert_allclose(hi, iv["hi_A4"], rtol=0, atol=1e-12)
    assert np.isclose(info["floor"], 0.05 * 2.0)


def test_e_a0w_equals_inverted_cdf_when_sites_balanced():
    rng = np.random.default_rng(7)
    rows = []
    for ig, sites_ in (("ENF", 10), ("GRA", 8)):
        for s in range(sites_):
            for mth in (1, 2):
                for _ in range(8):  # 8 days per site per month in every cell
                    rows.append((f"{ig}{s}", ig, mth, rng.normal() + (ig == "GRA") * 3 + mth))
    calib = pd.DataFrame(rows, columns=["site_id", "igbp", "month", "y"])
    test = pd.DataFrame({"igbp": ["ENF", "GRA", "ENF", "XXX"], "month": [1, 2, 2, 1]})
    lo, hi, fb = ct.a0w_intervals(calib, test)
    for i in range(3):
        g = calib[(calib.igbp == test.igbp[i]) & (calib.month == test.month[i])]
        exp = np.quantile(g["y"], [0.05, 0.95], method="inverted_cdf")
        assert np.allclose([lo[i], hi[i]], exp), (i, lo[i], hi[i], exp)
    exp = np.quantile(calib["y"], [0.05, 0.95], method="inverted_cdf")
    assert np.allclose([lo[3], hi[3]], exp)
    assert fb["n_test_rows_cell"] == 3 and fb["n_test_rows_global_fallback"] == 1


def test_e2_a0w_unbalanced_sites_get_equal_mass():
    # one site with 90 low days, one with 10 high days (+ filler sites): site-equal mass moves the quantile up
    rows = [("a", "ENF", 1, 0.0)] * 90 + [("b", "ENF", 1, 10.0)] * 10
    calib = pd.DataFrame(rows, columns=["site_id", "igbp", "month", "y"])
    test = pd.DataFrame({"igbp": ["ENF"], "month": [1]})
    lo, hi, _ = ct.a0w_intervals(calib, test)
    assert hi[0] == 10.0 and lo[0] == 0.0
    assert np.quantile(calib["y"], 0.95, method="inverted_cdf") == 10.0
    assert ct._wquantile(calib["y"], calib["site_id"], [0.5])[0] == 0.0  # half the mass at 0
    assert ct._wquantile(calib["y"], calib["site_id"], [0.51])[0] == 10.0


def _exchangeable_preds(rng, n_cal, n_test, n_folds, days):
    rows = []
    for i in range(n_cal):
        y = rng.normal() + rng.normal(size=days)  # site random effect + noise
        rows.append(pd.DataFrame({"site_id": f"c{i}", "date": pd.date_range("2019-01-01", periods=days), "y": y,
                                  "role": "calib", "fit": str(i % n_folds)}))
    for i in range(n_test):
        y = rng.normal() + rng.normal(size=days)
        for k in range(n_folds):
            rows.append(pd.DataFrame({"site_id": f"t{i}", "date": pd.date_range("2020-01-01", periods=days), "y": y,
                                      "role": "test_fold", "fit": str(k)}))
    p = pd.concat(rows, ignore_index=True)
    return _pred_cols(p, np.zeros(len(p)), 1.0)


def test_f_split_conformal_covers_exchangeable_sites():
    # 1000 calibration sites in 10 folds (100 per fold): coverage 0.90 +/- 0.02. The site-equal quantile puts the test
    # point at mass 1 of K+1, so with K sites per fold the expected coverage is about 0.90 * (K + 1) / K.
    rng = np.random.default_rng(8)
    p = _exchangeable_preds(rng, 1000, 100, 10, 30)
    sdf, _ = ct.split_per_fold(p, None, 0.10)
    assert sdf["fold"].nunique() == 10
    for arm in ("S4", "S5", "S9"):
        ps = ct.per_site_folds(sdf, arm, 0.10)
        assert len(ps) == 100
        m = ps["coverage"].mean()
        print("test (f)", arm, "mean coverage", m)
        assert 0.88 <= m <= 0.92, (arm, m)


def test_f2_small_folds_are_conservative_by_design():
    # 200 sites in 10 folds (20 per fold, as in the real design at 16-17): expected coverage 0.90 * 21 / 20 = 0.945
    rng = np.random.default_rng(9)
    p = _exchangeable_preds(rng, 200, 100, 10, 30)
    sdf, _ = ct.split_per_fold(p, None, 0.10)
    m = ct.per_site_folds(sdf, "S4", 0.10)["coverage"].mean()
    print("test (f2) mean S4 coverage at 20 sites per fold", m)
    assert 0.925 <= m <= 0.965


def test_g_geo_clusters():
    s = pd.DataFrame({"site_id": ["a", "b", "c", "d"], "tower_lat": [38.00, 38.09, 40.0, 38.4],
                      "tower_lon": [-121.0, -121.0, -100.0, -121.0]})
    m = ct.geo_clusters(s, ["a", "b", "c"], 50)
    assert m["a"] == m["b"] != m["c"] and len(set(m.values())) == 2
    # single linkage: a-b 10 km, b-d 34 km, a-d 44 km: chain joins; c stays alone
    m2 = ct.geo_clusters(s, ["a", "b", "c", "d"], 50)
    assert m2["a"] == m2["b"] == m2["d"] != m2["c"]
    m3 = ct.geo_clusters(s, ["a", "b", "d"], 20)
    assert m3["a"] == m3["b"] != m3["d"]


def test_h_stage_entry_point_on_fixture(tmp_path):
    import json
    import os
    import subprocess
    sys.path.insert(0, str(ROOT / "tests"))
    import fixtures_03b as fx
    fx.write_all(tmp_path)
    env = dict(os.environ, FC_ROOT=str(ROOT), FC_DAILY=str(tmp_path / "daily"), FC_ALLOW_DRY="1",
               FC_IN_ROOT=str(tmp_path / "stage02"), FC_STAGE03_ROOT=str(tmp_path / "stage03"),
               FC_OUT_ROOT=str(tmp_path / "out"), FC_TASK="0", FC_N_BOOT="40")
    r = subprocess.run([sys.executable, str(ROOT / "stages/03b_controls.py")], env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    d = tmp_path / "out" / "spatial_GPP"
    assert {"summary.csv", "contrasts.csv", "per_site.csv", "red_line.csv", "clusters.csv", "manifest.json"} <= \
        {p.name for p in d.iterdir()}
    s = pd.read_csv(d / "summary.csv")
    assert {"ci_lo_geo", "ci_hi_geo"} <= set(s.columns)
    assert set(json.loads((d / "manifest.json").read_text())["known_answer"]) == {"A4", "A9"}
    # a tampered stage-03 summary must stop the job before any output
    bad = pd.read_csv(tmp_path / "stage03" / "spatial_GPP" / "summary.csv")
    bad.loc[(bad.arm == "A9") & (bad.metric == "site_weighted_coverage"), "estimate"] += 1e-6
    bad.to_csv(tmp_path / "stage03" / "spatial_GPP" / "summary.csv", index=False)
    env["FC_OUT_ROOT"] = str(tmp_path / "out2")
    r2 = subprocess.run([sys.executable, str(ROOT / "stages/03b_controls.py")], env=env, capture_output=True, text=True)
    assert r2.returncode == 1 and "FAIL" in r2.stdout and not (tmp_path / "out2").exists()


def _geo_setup(rng):
    p, sites = _stage02_like(rng, n_cal_sites=30, n_folds=3, n_test_sites=4)
    sites = sites.copy()
    sites["tower_lat"] = rng.uniform(30, 40, len(sites))
    sites["tower_lon"] = rng.uniform(-100, -80, len(sites))
    m = p.merge(sites, on="site_id")
    return m[m.role == "calib"].reset_index(drop=True), m[m.role == "test"].reset_index(drop=True), sites


def test_i_a8_equals_a4_a9_when_all_beta_one():
    rng = np.random.default_rng(11)
    calib, test, sites = _geo_setup(rng)
    iv, _ = ev.build_arms(calib, test)
    for score, arm in (("residual", "A4"), ("cqr_qrf", "A9")):
        lo, hi, info = ct.geo_weighted_intervals(calib, test, sites, 0.10, 20, score, b_override=1e12)
        np.testing.assert_array_equal(lo, iv[f"lo_{arm}"].to_numpy())
        np.testing.assert_array_equal(hi, iv[f"hi_{arm}"].to_numpy())
        assert info["n_fallback"] == 0


def test_j_a8_near_towers_with_large_scores_widen_threshold():
    rng = np.random.default_rng(12)
    cal_sites = [f"c{i:02d}" for i in range(60)]
    near = set(cal_sites[:20])
    rows, coords = [], {}
    for s in cal_sites:
        n = 20
        big = s in near
        coords[s] = (35.0 + 0.1 * rng.random(), -90.0 + 0.1 * rng.random()) if big else (-30.0 + rng.random(), 100 + rng.random())
        y = (5.0 if big else 0.5) * rng.random(n)
        rows.append(pd.DataFrame({"site_id": s, "y": y, "xgb_mean": 0.0}))
    calib = pd.concat(rows, ignore_index=True)
    for c in ("qrf_q05", "qrf_q95", "lgb_q05", "lgb_q95"):
        calib[c] = 0.0
    coords["tn"], coords["tf"] = (35.05, -90.05), (-30.5, 100.5)
    sites = pd.DataFrame([(k, *v) for k, v in coords.items()], columns=["site_id", "tower_lat", "tower_lon"])
    test = pd.DataFrame({"site_id": ["tn", "tf"], "y": 0.0, "xgb_mean": 0.0, "qrf_q05": 0.0, "qrf_q95": 0.0})
    lo, hi, info = ct.geo_weighted_intervals(calib, test, sites, 0.10, 18, "residual")
    q_near, q_far = hi[0], hi[1]
    assert info["n_fallback"] == 0 and q_near > 4.0 and q_far < 1.0 and q_near > q_far
    assert q_near > info["q_unweighted"] > q_far


def test_k_a8_fallback_counted_when_mass_too_small():
    rng = np.random.default_rng(13)
    calib, test, sites = _geo_setup(rng)
    lo, hi, info = ct.geo_weighted_intervals(calib, test, sites, 0.10, 2, "residual")  # k = 2 -> sum beta < 9
    assert info["n_fallback"] == info["n_towers"] and np.isfinite(hi).all()
    iv, _ = ev.build_arms(calib, test)
    np.testing.assert_array_equal(hi, iv["hi_A4"].to_numpy())


def test_l_bridge_equals_split_when_full_fit_equals_fold_fits():
    """B arms reuse fold k's S threshold on the full-fit test predictions: identical predictions -> identical intervals;
    different predictions -> different intervals (the bridge isolates the test predictor)."""
    rng = np.random.default_rng(3)
    p, sites = _stage02_like(rng, n_cal_sites=30, n_folds=4, identical=True)
    sdf, sq = ct.split_per_fold(p, sites, 0.10)
    bdf = ct.bridge_per_fold(p, sq)
    key = ["fold", "site_id", "date"]
    m = sdf.merge(bdf, on=key, suffixes=("", "_b"))
    assert len(m) == len(sdf) == len(bdf)
    for s_arm, b_arm in (("S4", "B4"), ("S5", "B5"), ("S9", "B9")):
        assert np.allclose(m[f"lo_{s_arm}"], m[f"lo_{b_arm}"], rtol=0, atol=1e-12)
        assert np.allclose(m[f"hi_{s_arm}"], m[f"hi_{b_arm}"], rtol=0, atol=1e-12)
    p2, sites2 = _stage02_like(np.random.default_rng(3), n_cal_sites=30, n_folds=4, identical=False)
    sdf2, sq2 = ct.split_per_fold(p2, sites2, 0.10)
    m2 = sdf2.merge(ct.bridge_per_fold(p2, sq2), on=key)
    assert not np.allclose(m2["hi_S4"], m2["hi_B4"])
    # the threshold itself is fold k's: width of B4 equals width of S4 row by row
    assert np.allclose(m2["hi_B4"] - m2["lo_B4"], m2["hi_S4"] - m2["lo_S4"], rtol=0, atol=1e-12)


# A8u (uniform_matched), A8g (no_test_mass)
def _manual_threshold(sc, csite, beta_by_site, test_mass, level=0.90 - 1e-12):
    us, codes, counts = np.unique(csite, return_inverse=True, return_counts=True)
    w = (np.array([beta_by_site[s] for s in us]) / counts)[codes]
    order = np.argsort(sc, kind="stable")
    cum = np.cumsum(w[order]) / (w.sum() + test_mass)
    idx = np.nonzero(cum >= level)[0]
    return np.inf if idx.size == 0 else float(sc[order][idx[0]])


def test_m_modes_equal_hcp_when_all_beta_one_except_no_test_mass_is_lower():
    rng = np.random.default_rng(21)
    calib, test, sites = _geo_setup(rng)
    _, hi_h, ih = ct.geo_weighted_intervals(calib, test, sites, 0.10, 20, "residual", b_override=1e12)
    _, hi_u, iu = ct.geo_weighted_intervals(calib, test, sites, 0.10, 20, "residual", b_override=1e12, mode="uniform_matched")
    _, hi_g, ig = ct.geo_weighted_intervals(calib, test, sites, 0.10, 20, "residual", b_override=1e12, mode="no_test_mass")
    np.testing.assert_array_equal(hi_h, hi_u)
    assert all(ig["q_by_tower"][j] <= ih["q_by_tower"][j] for j in ih["q_by_tower"])
    assert iu["mode"] == "uniform_matched" and ig["mode"] == "no_test_mass"


def test_n_modes_match_manual_weighted_quantiles():
    rng = np.random.default_rng(22)
    calib, test, sites = _geo_setup(rng)
    sc = np.abs(calib["y"].to_numpy(float) - calib["xgb_mean"].to_numpy(float))
    csite = calib["site_id"].to_numpy()
    coords = sites.drop_duplicates("site_id").set_index("site_id")
    us = np.unique(csite)
    for mode in ("hcp", "uniform_matched", "no_test_mass"):
        _, _, info = ct.geo_weighted_intervals(calib, test, sites, 0.10, 8, "residual", mode=mode)
        for j, qj in info["q_by_tower"].items():
            d = ct._haversine_km(coords.loc[j, "tower_lat"], coords.loc[j, "tower_lon"],
                                 coords.loc[us, "tower_lat"].to_numpy(float), coords.loc[us, "tower_lon"].to_numpy(float))
            b = info["b_km"][j]
            beta = np.exp(-(d ** 2) / (2 * b ** 2))
            assert abs(beta.sum() - info["sum_beta"][j]) < 1e-9
            if mode == "uniform_matched":
                beta = np.full(beta.shape, beta.sum() / beta.size)
            want = _manual_threshold(sc, csite, dict(zip(us, beta)), 0.0 if mode == "no_test_mass" else 1.0)
            if np.isinf(want):
                assert j in info["fallback_towers"]
            else:
                assert qj == want, (mode, j, qj, want)


def test_o_uniform_matched_removes_locality_but_keeps_level():
    """Planted: 20 near towers with large scores. A8 (hcp) is large at the near test tower; A8u spreads the same mass over
    all towers, so it falls back to the global quantile at a higher level; A8g drops the +inf mass, so it is <= A8."""
    rng = np.random.default_rng(23)
    cal_sites = [f"c{i:02d}" for i in range(60)]
    near = set(cal_sites[:20])
    rows, coords = [], {}
    for s in cal_sites:
        big = s in near
        coords[s] = (35.0 + 0.1 * rng.random(), -90.0 + 0.1 * rng.random()) if big else (-30.0 + rng.random(), 100 + rng.random())
        rows.append(pd.DataFrame({"site_id": s, "y": (5.0 if big else 0.5) * rng.random(20), "xgb_mean": 0.0}))
    calib = pd.concat(rows, ignore_index=True)
    for c in ("qrf_q05", "qrf_q95", "lgb_q05", "lgb_q95"):
        calib[c] = 0.0
    coords["tn"] = (35.05, -90.05)
    sites = pd.DataFrame([(k, *v) for k, v in coords.items()], columns=["site_id", "tower_lat", "tower_lon"])
    test = pd.DataFrame({"site_id": ["tn"], "y": 0.0, "xgb_mean": 0.0, "qrf_q05": 0.0, "qrf_q95": 0.0})
    _, hi_h, ih = ct.geo_weighted_intervals(calib, test, sites, 0.10, 18, "residual")
    _, hi_u, iu = ct.geo_weighted_intervals(calib, test, sites, 0.10, 18, "residual", mode="uniform_matched")
    _, hi_g, ig = ct.geo_weighted_intervals(calib, test, sites, 0.10, 18, "residual", mode="no_test_mass")
    assert hi_h[0] > 4.0 and hi_u[0] < hi_h[0] and hi_g[0] <= hi_h[0]
    assert iu["sum_beta"]["tn"] == ih["sum_beta"]["tn"]


def test_p_site_vectors_identical_vectors_equal_a4_and_missing_sites_raise():
    """A8e: with every tower at the same point in vector space all beta are 1 -> A4 exactly; a missing tower raises."""
    rng = np.random.default_rng(31)
    calib, test, sites = _geo_setup(rng)
    iv, _ = ev.build_arms(calib, test)
    ids = sorted(set(calib["site_id"]) | set(test["site_id"]))
    V = pd.DataFrame(np.ones((len(ids), 3)), index=ids)
    lo, hi, info = ct.geo_weighted_intervals(calib, test, sites, 0.10, 20, "residual", site_vectors=V)
    np.testing.assert_array_equal(hi, iv["hi_A4"].to_numpy())
    assert info["space"] == "vector"
    with pytest.raises(ValueError):
        ct.geo_weighted_intervals(calib, test, sites, 0.10, 20, "residual", site_vectors=V.iloc[1:])


def test_q_site_vectors_route_weight_by_vector_distance_not_geography():
    """Planted: towers geographically far but close in vector space carry the weight."""
    rng = np.random.default_rng(32)
    cal_sites = [f"c{i:02d}" for i in range(60)]
    near_v = set(cal_sites[:20])
    rows, coords, vecs = [], {}, {}
    for i, s in enumerate(cal_sites):
        coords[s] = (rng.uniform(-50, 50), rng.uniform(-170, 170))  # geography unrelated to the scores
        vecs[s] = (0.0 + 0.01 * rng.random(), 0.0) if s in near_v else (10.0 + rng.random(), 10.0)
        rows.append(pd.DataFrame({"site_id": s, "y": (5.0 if s in near_v else 0.5) * rng.random(20), "xgb_mean": 0.0}))
    calib = pd.concat(rows, ignore_index=True)
    for c in ("qrf_q05", "qrf_q95", "lgb_q05", "lgb_q95"):
        calib[c] = 0.0
    coords["t"], vecs["t"] = (0.0, 0.0), (0.005, 0.0)
    sites = pd.DataFrame([(k, *v) for k, v in coords.items()], columns=["site_id", "tower_lat", "tower_lon"])
    test = pd.DataFrame({"site_id": ["t"], "y": 0.0, "xgb_mean": 0.0, "qrf_q05": 0.0, "qrf_q95": 0.0})
    V = pd.DataFrame.from_dict(vecs, orient="index")
    _, hi_v, iv_ = ct.geo_weighted_intervals(calib, test, sites, 0.10, 18, "residual", site_vectors=V)
    _, hi_g, ig_ = ct.geo_weighted_intervals(calib, test, sites, 0.10, 18, "residual")
    assert hi_v[0] > 4.0 and hi_v[0] > hi_g[0]
