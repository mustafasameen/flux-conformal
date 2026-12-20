"""Stage 03e known answers ((i)-(vii)), brute-force equality of the fast threshold search, the no-response
invariant, and a fixture dry run of stages/03e_locality.py and stages/03e_read.py (REPRO pass, planted defects)."""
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
sys.path.insert(0, str(ROOT / "tests"))

from fluxcp import conformal as cf  # noqa: E402
from fluxcp import controls as ct  # noqa: E402
from fluxcp import evaluate as ev  # noqa: E402
from fluxcp import locality as lc  # noqa: E402
from fluxcp import rlcp  # noqa: E402
import test_controls as tc  # noqa: E402  (reuses its fixtures)

TOL = 1e-9


# ------------------------------------------------------------------ small builders
def _vec_frames(site_ids, rng, missing=(), partly_missing=()):
    """emb (site_id + pc_00..15, constant per (site, emb_year) pair, uneven day counts) and drivers (site_id + 12 columns plus
    response columns that must never be read), plus the manifest's missing list."""
    erows, drows, miss = [], [], []
    for s in site_ids:
        shift = rng.normal(size=16)
        for yr in (2019, 2020):
            n = int(rng.integers(3, 12))
            pc = shift + rng.normal(size=16) * 0.5
            if s in missing or (s, yr) in partly_missing:
                pc = np.zeros(16)
                miss.append(f"{s}|{yr}")
            f = pd.DataFrame(np.tile(pc, (n, 1)), columns=lc.PC_COLS)
            f.insert(0, "site_id", s)
            erows.append(f)
        nd = int(rng.integers(5, 20))
        d = pd.DataFrame(rng.normal(size=(nd, 12)) + rng.normal(size=12), columns=lc.DRIVER_COLS)
        d.insert(0, "site_id", s)
        drows.append(d)
    return pd.concat(erows, ignore_index=True), pd.concat(drows, ignore_index=True), miss


def _setup(seed, **kw):
    rng = np.random.default_rng(seed)
    calib, test, sites = tc._geo_setup(rng)
    emb, drv, miss = _vec_frames(list(sites["site_id"]), rng, **kw)
    cal_sites = sorted(calib["site_id"].unique())
    vecs, einfo = lc.scenario_vectors(emb, miss, drv, cal_sites)
    return calib, test, sites, vecs, einfo, cal_sites


def _noy(test):
    return test.drop(columns=["y"])


def _xyz_frame(sites):
    c = sites.drop_duplicates("site_id").set_index("site_id")
    return pd.DataFrame(rlcp.sphere_xyz(c["tower_lat"].to_numpy(float), c["tower_lon"].to_numpy(float)), index=c.index)


# ------------------------------------------------------------------ (i) identical vectors
def test_i_identical_vectors_reproduce_uniform_masses():
    calib, test, sites = tc._geo_setup(np.random.default_rng(31))
    V = pd.DataFrame(0.0, index=sites["site_id"], columns=["a", "b", "c"])
    lo, hi, info = lc.weighted_with_vectors(calib, _noy(test), sites, V, 0.10, 20, "cqr_qrf")
    iv, _ = ev.build_arms(calib, test)
    np.testing.assert_array_equal(lo, iv["lo_A9"].to_numpy())
    np.testing.assert_array_equal(hi, iv["hi_A9"].to_numpy())
    assert info["n_fallback"] == 0 and info["n_site_equal_missing_vector"] == 0
    # A8qu with beta = 1 on every tower (b huge): uniform weights, the same masses
    l2, h2, _ = ct.geo_weighted_intervals(calib, test, sites, 0.10, 20, "cqr_qrf", b_override=1e12, mode="uniform_matched")
    np.testing.assert_array_equal(lo, l2)
    np.testing.assert_array_equal(hi, h2)


# ------------------------------------------------------------------ (ii) S with the identity permutation is E
def test_ii_shuffled_identity_permutation_reproduces_A8qe_and_real_shuffle_differs():
    rng = np.random.default_rng(32)
    calib, test, sites = tc._geo_setup(rng)
    emb, drv, miss = _vec_frames(list(sites["site_id"]), rng)
    cal_sites = sorted(calib["site_id"].unique())
    v_id, _ = lc.scenario_vectors(emb, miss, drv, cal_sites, shuffle_perm="identity")
    iv, info, _ = lc.build_intervals(calib, _noy(test), sites, v_id, seeds=(0,))
    for c in ("lo", "hi"):
        np.testing.assert_array_equal(iv[f"{c}_A8qs"].to_numpy(), iv[f"{c}_A8qe"].to_numpy())
    v_real, _ = lc.scenario_vectors(emb, miss, drv, cal_sites)
    iv2, _, _ = lc.build_intervals(calib, _noy(test), sites, v_real, seeds=(0,))
    np.testing.assert_array_equal(iv2["hi_A8qe"].to_numpy(), iv["hi_A8qe"].to_numpy())
    assert not np.array_equal(iv2["hi_A8qs"].to_numpy(), iv2["hi_A8qe"].to_numpy())


# ------------------------------------------------------------------ (iii) per-day RLCP at h = inf, U = 1
def test_iii_perday_infinite_bandwidth_U_one_is_site_equal():
    calib, test, sites = tc._geo_setup(np.random.default_rng(33))
    xyz = _xyz_frame(sites)
    sc = rlcp._scores(calib, "cqr_qrf")
    q_ref = cf.calibrate(sc, calib["site_id"].to_numpy(), 0.10, "site_equal")
    q, empty, fb, miss, info = lc.rlcp_perday(calib, _noy(test), xyz, np.inf, 0.10, seed=3, force_U=1.0)
    assert not empty.any() and not fb.any() and not miss.any()
    np.testing.assert_array_equal(q, np.full(len(test), q_ref))
    lo, hi = lc.intervals_from_q(_noy(test), q, empty)
    clo, chi = ct._raw("qrf_q05", "qrf_q95", calib)
    tlo, thi = ct._raw("qrf_q05", "qrf_q95", test)
    qq = cf.calibrate(cf.cqr_scores(calib["y"], clo, chi), calib["site_id"].to_numpy(), 0.10, "site_equal")
    np.testing.assert_array_equal(hi, thi + qq)
    np.testing.assert_array_equal(lo, tlo - qq)
    # a huge finite h behaves the same (ratios, no overflow)
    q2 = lc.rlcp_perday(calib, _noy(test), xyz, 1e15, 0.10, seed=3, force_U=1.0)[0]
    np.testing.assert_allclose(q2, q, atol=1e-12)


def test_iii_b_one_day_per_tower_equals_the_tower_level_03d_code_when_the_level_is_positive():
    rng = np.random.default_rng(34)
    calib, test, sites = tc._geo_setup(rng)
    one = test.sort_values(["site_id", "date"]).groupby("site_id").head(1).reset_index(drop=True)
    xyz = _xyz_frame(sites)
    for h in (300.0, 1500.0):
        q, empty, fb, _, _ = lc.rlcp_perday(calib, _noy(one), xyz, h, 0.10, seed=5)
        lo, hi, info = rlcp.rlcp_intervals(calib, one, sites, 0.10, "cqr_qrf", h=h, seed=5)
        ok = ~empty
        assert ok.any()
        tlo, thi = ct._raw("qrf_q05", "qrf_q95", one)
        np.testing.assert_allclose((hi - thi)[ok], q[ok], atol=1e-12)
        assert (fb == np.array([t in info["fallback_towers"] for t in one["site_id"]])).all()


# ------------------------------------------------------------------ (iv) empty set
def test_iv_level_at_or_below_zero_gives_empty_interval_width_zero_not_covered():
    calib, test, sites = tc._geo_setup(np.random.default_rng(35))
    xyz = _xyz_frame(sites)
    t = _noy(test)
    q, empty, fb, _, info = lc.rlcp_perday(calib, t, xyz, 1e-3, 0.10, seed=1, force_U=0.0)  # w_t ~ 1, level ~ -0.1
    assert empty.all() and np.isnan(q).all() and not fb.any() and info["n_empty_days"] == len(t)
    lo, hi = lc.intervals_from_q(t, q, empty)
    iv = test[["site_id", "date", "y"]].copy()
    iv["y"] = 0.5 * sum(ct._raw("qrf_q05", "qrf_q95", test))  # the response sits exactly on the empty set's centre
    lc.add_arm(iv, "x", lo, hi, empty)
    p = lc.per_site_arm_floored(iv, "x")
    assert (p["coverage"] == 0).all() and (p["mean_width"] == 0).all()
    # a nonpositive level mixed with positive ones: only the empty days lose coverage and width
    calib2, test2, sites2 = tc._geo_setup(np.random.default_rng(36))
    q2, e2, f2, _, _ = lc.rlcp_perday(calib2, _noy(test2), _xyz_frame(sites2), 800.0, 0.10, seed=2)
    assert np.isfinite(q2[~e2]).all() and np.isnan(q2[e2]).all()
    # the level function directly: level = 0.9 - (1 - U) w_t, empty iff <= 0
    idx = lc.CalibIndex(calib2)
    Xc = _xyz_frame(sites2).loc[idx.usites].to_numpy()
    o = lc.rlcp_tower_days(idx, Xc, Xc[0] + 1.0, 0.01, np.zeros((3, 3)), np.array([0.0, 0.5, 1.0]))
    assert o["empty"].tolist() == (o["level"] <= 0).tolist() and o["empty"][0]
    # inverted CQR intervals (negative width) are floored too
    lo3, hi3, bad = lc.normalise_floored(np.array([1.0, 2.0]), np.array([0.0, 3.0]))
    assert bad.tolist() == [True, False] and (hi3 - lo3).tolist() == [0.0, 1.0]


# ------------------------------------------------------------------ (v) width matching on floored widths
def test_v_every_wm_arm_matches_its_floored_target_to_1e9_and_ignores_responses():
    calib, test, sites, vecs, _, _ = _setup(37)
    iv, info, runs = lc.build_intervals(calib, _noy(test), sites, vecs, seeds=(0, 1))
    wm = lc.apply_width_matched(iv, _noy(test), lc.BASE_ARMS)
    assert set(wm) == {f"{g}_wm" for g in lc.BASE_ARMS}
    for g in lc.BASE_ARMS:
        assert abs(lc.mean_floored_width(iv, f"{g}_wm") - lc.mean_floored_width(iv, g)) <= TOL
        assert wm[f"{g}_wm"]["abs_err"] <= TOL
        assert (iv[f"hi_{g}_wm"] - iv[f"lo_{g}_wm"]).min() >= 0
    # edge targets: 0, and one far above the raw width; arms with empty days and inverted rows are matched on floored widths
    for target in (0.0, 1e4):
        lo, hi, c, bad = lc.width_matched_floored(_noy(test), target)
        f = test[["site_id"]].copy()
        f["lo_g"], f["hi_g"], f["empty_g"] = lo, hi, bad
        assert abs(lc.mean_floored_width(f, "g") - target) <= TOL
    lo, hi = np.array([1.0, 0.0, 5.0, 2.0]), np.array([0.0, 4.0, 4.0, 3.0])  # two inverted rows
    f = pd.DataFrame({"site_id": ["a", "a", "b", "b"]})
    lc.add_arm(f, "g", lo, hi)
    assert (f["hi_g"] - f["lo_g"]).tolist() == [0.0, 4.0, 0.0, 1.0] and abs(lc.mean_floored_width(f, "g") - 1.25) < TOL


# ------------------------------------------------------------------ (vi) the missing 20e check (ii-b)
def _sim_perday_cov(n_tow, h, n_rep, n_day=20, seed=5):
    rng = np.random.default_rng(seed)
    covs = []
    for rep in range(n_rep):
        lat, lon = rng.uniform(30, 50, n_tow), rng.uniform(-120, -80, n_tow)
        sid = np.array([f"s{i:03d}" for i in range(n_tow)])
        y = rng.standard_normal((n_tow, n_day))
        z = np.zeros(n_day * (n_tow - 1))
        calib = pd.DataFrame({"site_id": np.repeat(sid[:-1], n_day), "y": y[:-1].ravel(), "qrf_q05": z, "qrf_q95": z})
        test = pd.DataFrame({"site_id": sid[-1], "date": np.arange(n_day), "qrf_q05": 0.0, "qrf_q95": 0.0})
        V = pd.DataFrame(rlcp.sphere_xyz(lat, lon), index=sid)
        q, empty, fb, _, _ = lc.rlcp_perday(calib, test, V, h, 0.10, seed=rep)
        lo, hi = lc.intervals_from_q(test, q, empty)
        covs.append(np.mean((y[-1] >= lo) & (y[-1] <= hi) & ~empty))
    return float(np.mean(covs))


def test_vi_perday_rlcp_marginal_coverage_at_finite_h_is_at_least_0p89():
    m = _sim_perday_cov(31, 1500.0, 2000)
    print("test (vi) per-day RLCP, 30 towers x 20 days, h=1500 km, coverage", m)
    assert m >= 0.89


# ------------------------------------------------------------------ (vii) determinism
def test_vii_seed_determinism_and_draw_order():
    calib, test, sites = tc._geo_setup(np.random.default_rng(38))
    xyz = _xyz_frame(sites)
    t = _noy(test)
    a = lc.rlcp_perday(calib, t, xyz, 800.0, 0.10, seed=7)
    b = lc.rlcp_perday(calib, t, xyz, 800.0, 0.10, seed=7)
    c = lc.rlcp_perday(calib, t, xyz, 800.0, 0.10, seed=8)
    np.testing.assert_array_equal(a[0], b[0])
    assert not np.array_equal(np.nan_to_num(a[0]), np.nan_to_num(c[0]))
    # draws follow sorted site_id then date: shuffling the rows changes nothing for any (site, date)
    perm = t.sample(frac=1.0, random_state=2)
    d = lc.rlcp_perday(calib, perm.reset_index(drop=True), xyz, 800.0, 0.10, seed=7)
    ka = pd.Series(a[0], index=pd.MultiIndex.from_frame(t[["site_id", "date"]]))
    kd = pd.Series(d[0], index=pd.MultiIndex.from_frame(perm[["site_id", "date"]]))
    pd.testing.assert_series_equal(ka.sort_index(), kd.sort_index(), check_names=False)
    # the per-day arm is more than one draw per tower: days of one tower get different U
    cv = a[4]["per_tower"]
    assert all(p["n_days"] > 1 for p in cv.values())


# ------------------------------------------------------------------ fast threshold search == brute force
@pytest.mark.parametrize("h", [np.inf, 1e6, 1500.0, 300.0, 40.0, 3.0])
def test_fast_search_equals_brute_force_cumsum(h):
    rng = np.random.default_rng(40)
    calib, test, sites = tc._geo_setup(rng)
    idx = lc.CalibIndex(calib)
    xyz = _xyz_frame(sites)
    Xc = xyz.loc[idx.usites].to_numpy()
    n_unreach = n_empty = 0
    for j in sorted(set(test["site_id"])):
        xj = xyz.loc[j].to_numpy()
        m = 400
        z = rng.standard_normal((m, 3))
        U = rng.random(m)
        o = lc.rlcp_tower_days(idx, Xc, xj, h, z, U, 0.10)
        A, D = o["A"], o["D"]
        for i in range(m):
            level0 = 0.9 - (1 - U[i]) / D[i]
            if level0 <= 0:
                assert o["empty"][i]
                n_empty += 1
                continue
            cum = np.cumsum(A[i][idx.codes][idx.order]) / D[i]
            hit = np.nonzero(cum >= level0 - TOL)[0]
            if hit.size == 0:
                assert o["fallback"][i] and o["q"][i] == idx.q_fallback
                n_unreach += 1
            else:
                assert not o["fallback"][i] and not o["empty"][i]
                assert o["q"][i] == idx.s_sorted[hit[0]]
    if h in (np.inf, 1500.0):
        assert n_empty == 0
    if h == 3.0:
        assert n_unreach + n_empty > 0  # the unreachable and empty branches are exercised


def test_fast_search_matches_conformal_quantile_with_tower_masses():
    """One day, masses from tower_masses, against cf.conformal_quantile(weights, w_test=1) at U = 1 (level 1 - alpha)."""
    rng = np.random.default_rng(41)
    calib, test, sites = tc._geo_setup(rng)
    idx = lc.CalibIndex(calib)
    xyz = _xyz_frame(sites)
    Xc = xyz.loc[idx.usites].to_numpy()
    sc = rlcp._scores(calib, "cqr_qrf")
    for h in (500.0, 2000.0):
        for j in sorted(set(test["site_id"])):
            z = rng.standard_normal((1, 3))
            o = lc.rlcp_tower_days(idx, Xc, xyz.loc[j].to_numpy(), h, z, np.array([1.0]), 0.10)
            A, D = o["A"][0], o["D"][0]
            w = A[idx.codes]
            q_ref = cf.conformal_quantile(sc, 0.10, weights=w, w_test=1.0)
            q = o["q"][0]
            assert q == (idx.q_fallback if np.isinf(q_ref) else q_ref)


# ------------------------------------------------------------------ vectors
def test_vectors_pairs_once_zscore_missing_and_shuffle():
    rng = np.random.default_rng(42)
    ids = [f"c{i:02d}" for i in range(12)] + ["t00", "t01"]
    emb, drv, miss = _vec_frames(ids, rng, missing=("c03", "t01"), partly_missing=(("c05", 2019),))
    E0, info = lc.tessera_vectors(emb, miss)
    assert set(info["towers_without_vector"]) == {"c03", "t01"}
    # c05: only its 2020 pair is valid; pairs are weighted once each, not by day counts
    e = emb[emb["site_id"] == "c05"]
    nz = e[(e[lc.PC_COLS] != 0).any(axis=1)].drop_duplicates()
    assert len(nz) == 1
    np.testing.assert_allclose(E0.loc["c05"].to_numpy(), nz[lc.PC_COLS].mean().to_numpy())
    e0 = emb[emb["site_id"] == "c00"].drop_duplicates()
    assert len(e0) == 2
    np.testing.assert_allclose(E0.loc["c00"].to_numpy(), e0[lc.PC_COLS].mean().to_numpy())
    # a manifest that disagrees with the data is refused
    with pytest.raises(ValueError):
        lc.tessera_vectors(emb, miss + ["c01|2019"])
    # drivers: mean over all days; a frame with a response column is refused (the invariant)
    C0 = lc.driver_vectors(drv)
    np.testing.assert_allclose(C0.loc["c02"].to_numpy(), drv[drv["site_id"] == "c02"][lc.DRIVER_COLS].mean().to_numpy())
    with pytest.raises(AssertionError):
        lc.driver_vectors(drv.assign(GPP=1.0))
    nontest = [s for s in ids if s.startswith("c")]
    vecs, _ = lc.scenario_vectors(emb, miss, drv, nontest)
    ref = vecs["E"].loc[[s for s in nontest if s != "c03"]]
    np.testing.assert_allclose(ref.mean().to_numpy(), 0.0, atol=1e-12)
    np.testing.assert_allclose(ref.std(ddof=0).to_numpy(), 1.0, atol=1e-12)
    C = vecs["C"].loc[nontest]
    np.testing.assert_allclose(C.mean().to_numpy(), 0.0, atol=1e-12)
    # S: the E rows permuted across the towers that have one; same rows, other places; no-vector towers stay empty
    E, S = vecs["E"], vecs["S"]
    have = sorted(E.index[E.notna().all(axis=1)])
    assert set(S.index[S.isna().any(axis=1)]) == {"c03", "t01"}
    np.testing.assert_allclose(np.sort(S.loc[have].to_numpy(), axis=0), np.sort(E.loc[have].to_numpy(), axis=0))
    perm = np.random.default_rng(0).permutation(len(have))
    np.testing.assert_array_equal(S.loc[have].to_numpy(), E.loc[have].to_numpy()[perm])
    assert not np.array_equal(S.loc[have].to_numpy(), E.loc[have].to_numpy())
    # towers without a vector: calibration ones are zero-filled and reported
    V2, filled = lc.fill_calibration(E, nontest)
    assert filled == ["c03"] and (V2.loc["c03"] == 0).all() and V2.loc["t01"].isna().all()


def test_missing_test_tower_vector_gets_site_equal_threshold_counted():
    calib, test, sites, vecs, einfo, cal = _setup(43, missing=("t01", "c04"))
    assert "t01" in einfo["towers_without_vector"]
    iv, info, runs = lc.build_intervals(calib, _noy(test), sites, vecs, seeds=(0,))
    sc = rlcp._scores(calib, "cqr_qrf")
    q_ref = cf.calibrate(sc, calib["site_id"].to_numpy(), 0.10, "site_equal")
    m = (test["site_id"] == "t01").to_numpy()
    tlo, thi = ct._raw("qrf_q05", "qrf_q95", test)
    for arm in ("A8qe", "A8qs"):
        assert info[arm]["missing_vector_towers"] == ["t01"]
        np.testing.assert_array_equal(iv.loc[m, f"hi_{arm}"].to_numpy(), (thi + q_ref)[m])
    pt = info["A8qer_d"]["per_tower"]["t01"]
    assert pt["site_equal_missing_vector"] and info["A8qer_d"]["n_site_equal_missing_vector_days"] == int(m.sum())
    assert "c04" in info["_filled_calibration_towers"]["E"]
    # A8qr_d (geographic) is unaffected by a missing embedding
    assert not info["A8qr_d"]["per_tower"]["t01"]["site_equal_missing_vector"]


# ------------------------------------------------------------------ no test response enters anything
def test_response_column_is_refused_by_every_builder_and_cannot_change_intervals():
    calib, test, sites, vecs, _, _ = _setup(44)
    with pytest.raises(AssertionError):
        lc.build_intervals(calib, test, sites, vecs, seeds=(0,))  # test carries y
    with pytest.raises(AssertionError):
        lc.rlcp_perday(calib, test, _xyz_frame(sites), 800.0)
    with pytest.raises(AssertionError):
        lc.width_matched_floored(test, 1.0)
    with pytest.raises(AssertionError):
        lc.weighted_with_vectors(calib, test, sites, vecs["E"], 0.10, 20, "cqr_qrf")


# ------------------------------------------------------------------ stage and reader on a fixture
def _write_daily(tmp):
    sites = pd.read_csv(tmp / "daily/sites.csv")
    rng = np.random.default_rng(7)
    ids = list(sites["site_id"])
    emb, drv, miss = _vec_frames(ids, rng, missing=("CAL003", "TST05"), partly_missing=(("CAL007", 2019),))
    dates = lambda n: pd.date_range("2019-06-01", periods=n)  # noqa: E731
    drv = pd.concat([g.assign(date=dates(len(g)), GPP=1e9, ET=1e9, NEE=1e9) for _, g in drv.groupby("site_id")], ignore_index=True)
    drv.to_parquet(tmp / "daily/daily.parquet", index=False)
    for scen in ("spatial", "TA40"):
        d = tmp / "data" / f"daily_emb_{scen}"
        d.mkdir(parents=True, exist_ok=True)
        emb.to_parquet(d / "daily.parquet", index=False)
        (d / "manifest.json").write_text(json.dumps({"stage04b": {"missing_pairs": miss}}))


def _env(tmp, out, task, n_boot="40", in_root=None):
    return dict(os.environ, FC_ROOT=str(ROOT), FC_DAILY=str(tmp / "daily"), FC_EMB_ROOT=str(tmp / "data"), FC_ALLOW_DRY="1",
                FC_IN_ROOT=str(in_root or tmp / "stage02"), FC_STAGE03_ROOT=str(tmp / "stage03"), FC_OUT_ROOT=str(out),
                FC_TASK=str(task), FC_N_BOOT=n_boot)


def test_stage_and_reader_on_fixture(tmp_path):
    import fixtures_03b as fx
    fx.write_all(tmp_path)
    _write_daily(tmp_path)  # needs sites.csv from the line above
    outs = []
    for t in range(4):  # stand-in for runs/stage03c: stage 03b's own code on the fixture, same n_boot
        r = subprocess.run([sys.executable, str(ROOT / "stages/03b_controls.py")], env=_env(tmp_path, tmp_path / "c", t),
                           capture_output=True, text=True)
        assert r.returncode == 0, r.stdout + r.stderr
        r = subprocess.run([sys.executable, str(ROOT / "stages/03e_locality.py")], env=_env(tmp_path, tmp_path / "e", t),
                           capture_output=True, text=True)
        assert r.returncode == 0, r.stdout + r.stderr
        outs.append(r.stdout)
    print("\n--- 03e_locality task 0 stdout ---\n" + outs[0])
    assert "== stage 03e preflight ==" in outs[0] and "CAVEAT" in outs[0] and "WIDTH_MATCH A8qe_wm" in outs[0]
    d = tmp_path / "e" / "spatial_GPP"
    assert {"per_site.csv", "summary.csv", "contrasts.csv", "seeds.csv", "calib.json", "manifest.json"} <= {p.name for p in d.iterdir()}
    man = json.loads((d / "manifest.json").read_text())
    assert "no guarantee" in man["caveat"] and "stages/03e_locality.py" in man["code_md5"] and "src/fluxcp/locality.py" in man["code_md5"]
    assert man["calibration_without_vector"]["E"] == ["CAL003"] and man["test_without_vector"]["E"] == ["TST05"]
    summ = pd.read_csv(d / "summary.csv")
    assert {"mean_deficit", "share_below_080", "p10_site_coverage"} <= set(summ["metric"])
    assert set(summ["arm"]) == set(lc.ALL_ARMS)
    seeds = pd.read_csv(d / "seeds.csv")
    assert len(seeds) == 10 and set(seeds["arm"]) == {"A8qr_d", "A8qer_d"} and set(seeds["seed"]) == set(range(5))
    ps = pd.read_csv(d / "per_site.csv")
    assert abs(seeds[(seeds.arm == "A8qr_d") & (seeds.seed == 0)]["site_weighted_coverage"].iloc[0]
               - ps[ps.arm == "A8qr_d"]["coverage"].mean()) < 1e-12
    ctr = pd.read_csv(d / "contrasts.csv")
    assert {"mean_deficit", "p10_site_coverage", "share_below_080", "coverage", "D_gain_diff"} <= set(ctr["column"])
    cj = json.loads((d / "calib.json").read_text())
    assert "no_test_response_in_inputs" in cj and all(w["abs_err"] <= TOL for w in cj["width_matched"].values())
    assert "TST05" in cj["rlcp_per_day"]["A8qer_d"]["per_tower"] and \
        cj["rlcp_per_day"]["A8qer_d"]["per_tower"]["TST05"]["site_equal_missing_vector"]

    # a different test response changes no interval: only scoring sees it
    alt = tmp_path / "stage02_alt"
    for cell in ("spatial_GPP",):
        (alt / cell).mkdir(parents=True)
        p = pd.read_parquet(tmp_path / "stage02" / cell / "preds.parquet")
        p.loc[p["role"] == "test", "y"] += 100.0
        p.to_parquet(alt / cell / "preds.parquet", index=False)
        (alt / cell / "manifest.json").write_text((tmp_path / "stage02" / cell / "manifest.json").read_text())
    r = subprocess.run([sys.executable, str(ROOT / "stages/03e_locality.py")], env=_env(tmp_path, tmp_path / "e_alt", 0, in_root=alt),
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    a = pd.read_parquet(d / "intervals.parquet")
    b = pd.read_parquet(tmp_path / "e_alt" / "spatial_GPP" / "intervals.parquet")
    cols = [c for c in a.columns if c.startswith(("lo_", "hi_", "empty_", "raw_"))]
    pd.testing.assert_frame_equal(a[cols], b[cols])
    assert not np.array_equal(a["y"], b["y"])

    env = dict(os.environ, FC_ROOT=str(ROOT), FC_ALLOW_DRY="1", FC_RUN_ROOT=str(tmp_path / "e"), FC_REPRO_ROOT=str(tmp_path / "c"))
    r = subprocess.run([sys.executable, str(ROOT / "stages/03e_read.py")], env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    print("\n--- 03e_read stdout (head) ---\n" + "\n".join(r.stdout.splitlines()[:12]))
    print("\n".join(l for l in r.stdout.splitlines() if l.startswith(("REPRO max", "E1 ", "E2 ", "E4 "))))
    for tag in ("REPRO max abs diff 0.00e+00", "-> PASS", "rows per arm", "E1 ", "E2 ", "E3 ", "E4 ", "E5 ", "CAVEAT"):
        assert tag in r.stdout, tag

    # planted 1e-6 change in a reproduced summary row must fail REPRO with exit 1
    cs = tmp_path / "c" / "spatial_GPP" / "summary.csv"
    good = pd.read_csv(cs)
    bad = good.copy()
    m = (bad.arm == "A8q") & (bad.metric == "site_weighted_coverage")
    bad.loc[m, "estimate"] += 1e-6
    bad.to_csv(cs, index=False)
    r2 = subprocess.run([sys.executable, str(ROOT / "stages/03e_read.py")], env=env, capture_output=True, text=True)
    assert r2.returncode == 1 and "REPRO FAIL" in (r2.stdout + r2.stderr) and "-> FAIL" in r2.stdout
    good.to_csv(cs, index=False)
    # a dropped row (row-count mismatch) also fails
    cp = tmp_path / "c" / "spatial_GPP" / "per_site.csv"
    gp = pd.read_csv(cp)
    gp.drop(index=gp[gp.arm == "A8q_k10"].index[0]).to_csv(cp, index=False)
    r3 = subprocess.run([sys.executable, str(ROOT / "stages/03e_read.py")], env=env, capture_output=True, text=True)
    assert r3.returncode == 1 and "ROW COUNT MISMATCH" in r3.stdout
    gp.to_csv(cp, index=False)

    # dry inputs without FC_ALLOW_DRY are refused
    env2 = _env(tmp_path, tmp_path / "refused", 0)
    env2["FC_ALLOW_DRY"] = "0"
    r4 = subprocess.run([sys.executable, str(ROOT / "stages/03e_locality.py")], env=env2, capture_output=True, text=True)
    assert r4.returncode != 0 and "REFUSE" in (r4.stdout + r4.stderr) and not (tmp_path / "refused").exists()
