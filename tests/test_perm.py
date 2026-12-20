"""Known answers for stage 03f-B (and its Amendment 1): the permutation test on synthetic calibration towers."""
import functools
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from fluxcp import property as pr  # noqa: E402

_spec = importlib.util.spec_from_file_location("stage03f_perm", ROOT / "stages" / "03f_perm.py")
perm_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(perm_mod)


def _towers(K=50, n=40, seed=0, spread=None):
    rng = np.random.default_rng(seed)
    spread = np.linspace(0.5, 3.0, K) if spread is None else spread
    site = np.repeat([f"T{k:03d}" for k in range(K)], n)
    s = np.concatenate([rng.normal(0, spread[k], n) for k in range(K)])
    wraw = np.abs(rng.normal(4, 0.5, K * n))
    return pr.CalTowers(site, s, wraw)


def test_identity_matches_evaluate_rule():
    T = _towers()
    D = perm_mod.dist_matrix(np.random.default_rng(1).normal(size=(T.K, 3)))
    q0, _ = pr.rule_g0(T)
    q_hat, _ = pr.rule_kernel(T, D, ("knn", 20))
    ref, *_ = pr.evaluate_rule(T, q_hat, q0, n_boot=10, seed=0)
    obs = perm_mod.point_stats(pr, T, D, q0)
    assert abs(obs["rho"] - ref["rho"]) <= 1e-12
    assert abs(obs["contrast"] - ref["contrast"]) <= 1e-12


def test_planted_space_is_extreme():
    """D5 (and Amendment 1): a planted space gives p_rho = 1/1001 with 1000 draws."""
    T = _towers()
    D = perm_mod.dist_matrix(T.q_own[:, None])   # position in the space = the tower's own quantile
    q0, _ = pr.rule_g0(T)
    obs, perm, summ = perm_mod.permutation_test(pr, T, D, q0, 1000, np.random.default_rng(2), log_every=0)
    assert obs["rho"] > 0.8
    assert summ["p_rho"] == pytest.approx(1 / 1001)


@functools.lru_cache(maxsize=None)
def _noise_replicates(n_days, R=50, n_perm=40):
    """50 noise-space replicates (Amendment 1): production p-values, randomized tie-break p_con, tie counts."""
    p_rho, p_con, p_con_rand, ties = [], [], [], []
    for r in range(R):
        T = _towers(K=30, n=n_days, seed=100 + r)
        D = perm_mod.dist_matrix(np.random.default_rng(200 + r).normal(size=(T.K, 2)))
        q0, _ = pr.rule_g0(T)
        obs, perm, summ = perm_mod.permutation_test(pr, T, D, q0, n_perm, np.random.default_rng(300 + r), log_every=0)
        c = perm["contrast"].to_numpy()
        lt, eq = int((c < obs["contrast"]).sum()), int((c == obs["contrast"]).sum())
        u = np.random.default_rng(400 + r).uniform()
        p_rho.append(summ["p_rho"]); p_con.append(summ["p_con"])
        p_con_rand.append((lt + u * (eq + 1)) / (n_perm + 1)); ties.append(eq)
    return np.array(p_rho), np.array(p_con), np.array(p_con_rand), np.array(ties)


def _ks(x):
    from scipy import stats
    return stats.kstest(x, "uniform").pvalue


def test_noise_p_rho_uniform():
    """D1, p_rho half: passes as registered."""
    assert _ks(_noise_replicates(20)[0]) > 0.01


@pytest.mark.xfail(strict=True, reason="D1 as registered FAILS for p_con (KS 0.000109): 20-day towers make the deficit "
                   "contrast tie with many draws and the (1 + #{<=})/(n+1) p-value is conservative; recorded, not relabelled "
                   "")
def test_noise_p_con_uniform_as_registered():
    assert _ks(_noise_replicates(20)[1]) > 0.01


def test_noise_p_con_random_tiebreak_uniform():
    """D2: with randomized tie-breaking the same replicates are uniform."""
    assert _ks(_noise_replicates(20)[2]) > 0.01


def test_noise_tie_free_fixture_uniform():
    """D3: 400 days per tower, production p formula: both p-values uniform, ties under 1% of draws."""
    p_rho, p_con, _, ties = _noise_replicates(400)
    assert _ks(p_rho) > 0.01 and _ks(p_con) > 0.01
    assert ties.sum() / (len(ties) * 40) < 0.01


@pytest.mark.parametrize("n_days", [20, 400])
def test_noise_p_con_valid_at_small_alpha(n_days):
    """D4: under the null the share of p_con at or below alpha is at most alpha + 2 binomial SE."""
    p_con = _noise_replicates(n_days)[1]
    for a in (0.05, 0.10):
        assert (p_con <= a).mean() <= a + 2 * np.sqrt(a * (1 - a) / len(p_con))


def test_permutation_preserves_geometry():
    rng = np.random.default_rng(3)
    D = perm_mod.dist_matrix(rng.normal(size=(25, 4)))
    pi = rng.permutation(25)
    Dp = D[np.ix_(pi, pi)]
    assert np.allclose(np.sort(D, axis=None), np.sort(Dp, axis=None))
    assert np.allclose(Dp[3], D[pi[3]][pi])   # tower 3 sees the distances of tower pi(3)


def test_task_table():
    assert len(perm_mod.TASKS) == 14
    assert perm_mod.TASKS[12] == ("spatial", "GPP", "C_k20", True)
    assert perm_mod.TASKS[13] == ("TA40", "GPP", "C_k20", True)
    assert sum(1 for t in perm_mod.TASKS if not t[3]) == 12
