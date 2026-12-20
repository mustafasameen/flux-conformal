"""Known answers for stage 03f-A."""
import numpy as np
import pytest

from fluxcp import conformal as cf
from fluxcp import property as pr


def _towers(K=40, n=60, seed=0, scale=None):
    rng = np.random.default_rng(seed)
    scale = rng.uniform(0.2, 3.0, K) if scale is None else scale
    site = np.repeat([f"T{k:03d}" for k in range(K)], n)
    s = np.concatenate([rng.normal(0, scale[k], n) for k in range(K)])
    wraw = rng.uniform(1.0, 2.0, K * n)
    return pr.CalTowers(site, s, wraw), scale


def test_g0_equals_site_equal_on_other_towers():
    T, _ = _towers()
    q0, _ = pr.rule_g0(T)
    for j in (0, 7, 39):
        keep = T.codes != j
        ref = cf.calibrate(T.s[keep], T.codes[keep], pr.ALPHA, "site_equal")
        assert q0[j] == pytest.approx(ref, abs=1e-12)


def test_identical_vectors_reduce_to_g0():
    T, _ = _towers()
    D = np.zeros((T.K, T.K))
    q0, _ = pr.rule_g0(T)
    for strength in [("knn", 10), ("ess", 20)]:
        q, _ = pr.rule_kernel(T, D, strength)
        np.testing.assert_allclose(q, q0, atol=1e-12)


def test_planted_space_is_found_and_random_space_is_not():
    T, scale = _towers(K=80, n=80, seed=1)
    D_planted = np.abs(scale[:, None] - scale[None, :])        # coordinate = the tower's spread
    q, _ = pr.rule_kernel(T, D_planted, ("ess", 20))
    assert pr.spearman(q, T.q_own) > 0.9
    rng = np.random.default_rng(5)
    z = rng.standard_normal((T.K, 3))
    D_rand = np.sqrt(((z[:, None, :] - z[None, :, :]) ** 2).sum(-1))
    qr_, _ = pr.rule_kernel(T, D_rand, ("ess", 20))
    assert abs(pr.spearman(qr_, T.q_own)) < 0.35


def test_ess_bandwidth_hits_target():
    rng = np.random.default_rng(2)
    d = rng.uniform(0, 10, 166)
    for t in (20, 40, 80):
        b = pr.bandwidth_ess(d, t)
        assert pr.kish_ess(pr.gaussian(d, b)) == pytest.approx(t, rel=1e-6)


def test_width_matched_constant_matches_floored_width():
    T, _ = _towers()
    q0, _ = pr.rule_g0(T)
    q = q0 + np.linspace(-0.5, 0.5, T.K)
    c, err, target = pr.width_matched_constant(T, q)
    assert err < 1e-9
    assert T.mean_floored_width(np.full(T.K, c)) == pytest.approx(target, abs=1e-9)


def test_qr_intercept_only_tracks_planted_feature():
    T, scale = _towers(K=60, n=60, seed=3)
    q, _ = pr.rule_qr(T, scale[:, None])
    assert pr.spearman(q, T.q_own) > 0.8


def test_evaluate_rule_pass_logic_on_planted_space():
    T, scale = _towers(K=80, n=80, seed=4)
    q0, _ = pr.rule_g0(T)
    D = np.abs(scale[:, None] - scale[None, :])
    q, _ = pr.rule_kernel(T, D, ("ess", 20))
    res, *_ = pr.evaluate_rule(T, q, q0, n_boot=500)
    assert res["rho_lo"] > 0 and res["contrast"] < 0 and res["pass"]
    res0, *_ = pr.evaluate_rule(T, q0, q0, n_boot=500)
    assert not res0["pass"]
