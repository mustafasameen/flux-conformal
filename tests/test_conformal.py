import numpy as np

from fluxcp.conformal import (
    calibrate, conformal_quantile, cqr_interval, cqr_scores, mondrian_calibrate,
    normalized_interval, normalized_scores, residual_interval, residual_scores,
    site_equal_weights,
)

ALPHA = 0.1


def test_quantile_rank_and_inf():
    assert conformal_quantile(np.arange(5.0), ALPHA) == np.inf
    assert conformal_quantile(np.arange(1.0, 10.0), ALPHA) == 9.0   # rank 9 of 9
    assert conformal_quantile(np.arange(1.0, 20.0), ALPHA) == 18.0  # ceil(20*.9)=18
    # unit weights reproduce the unweighted rule
    s = np.random.default_rng(0).random(37)
    assert conformal_quantile(s, ALPHA, weights=np.ones(37)) == conformal_quantile(s, ALPHA)
    assert site_equal_weights(["a", "a", "b"]).tolist() == [0.5, 0.5, 1.0]


def test_iid_pooled_coverage():
    covs = []
    for r in range(200):
        rng = np.random.default_rng(1000 + r)
        xc = rng.normal(size=400)
        q = conformal_quantile(residual_scores(xc + rng.normal(size=400), xc), ALPHA)
        xt = rng.normal(size=20000)
        yt = xt + rng.normal(size=20000)
        lo, hi = residual_interval(xt, q)
        covs.append(np.mean((yt >= lo) & (yt <= hi)))
    assert 0.895 <= np.mean(covs) <= 0.915


def _sites(rng, n_sites):
    big = rng.random(n_sites) < 0.5
    n_days = np.where(big, 1000, 10)
    s = np.where(big, 0.2, 2.0)
    b = rng.normal(0, s)
    g = np.repeat(np.arange(n_sites), n_days)
    return g, np.repeat(b, n_days) + rng.normal(0, 0.3, g.size)  # y - yhat


def test_hierarchical_site_equal_vs_pooled():
    cov = {"pooled": [], "site_equal": [], "subsample": []}
    for r in range(50):
        rng = np.random.default_rng(r)
        gc, res = _sites(rng, 60)
        gt, rt = _sites(rng, 400)
        sc = np.abs(res)
        for m in cov:
            q = calibrate(sc, gc, ALPHA, m, rng=np.random.default_rng(500 + r))
            hit = (np.abs(rt) <= q).astype(float)
            cov[m].append(np.bincount(gt, hit) .__truediv__(np.bincount(gt)).mean())
    assert 0.86 <= np.mean(cov["site_equal"]) <= 0.95
    assert np.mean(cov["pooled"]) < 0.80
    assert 0.86 <= np.mean(cov["subsample"]) <= 0.96


def test_cqr_calibration():
    rng = np.random.default_rng(1)

    def draw(n):
        x = rng.uniform(0, 3, n)
        y = x + (0.5 + x) * rng.normal(size=n)
        h = 0.5 * 1.6449 * (0.5 + x)  # half of the true 5/95% offsets
        return y, x - h, x + h

    yc, lc, hc = draw(5000)
    q = conformal_quantile(cqr_scores(yc, lc, hc), ALPHA)
    y, lo, hi = draw(200000)
    assert np.mean((y >= lo) & (y <= hi)) < 0.70
    lo2, hi2 = cqr_interval(lo, hi, q)
    assert 0.88 <= np.mean((y >= lo2) & (y <= hi2)) <= 0.92


def test_normalized_helpers():
    assert normalized_scores([3.0], [1.0], [2.0])[0] == 1.0
    lo, hi = normalized_interval(np.array([1.0]), np.array([2.0]), 1.5)
    assert (lo[0], hi[0]) == (-2.0, 4.0)


def test_mondrian_strata():
    rng = np.random.default_rng(7)

    def draw(n_sites_by_stratum, days=50):
        g, st, res = [], [], []
        sid = 0
        for k, (sd, ns) in enumerate(n_sites_by_stratum):
            for _ in range(ns):
                g += [sid] * days
                st += [k] * days
                res.append(rng.normal(0, sd, days))
                sid += 1
        return np.array(g), np.array(st), np.concatenate(res)

    spec = [(0.5, 40), (3.0, 40), (1.0, 3)]
    g, st, res = draw(spec)
    sc = np.abs(res)
    qs, fb = mondrian_calibrate(sc, g, st, ALPHA, "pooled", min_sites=5)
    assert fb == {0: False, 1: False, 2: True}
    assert qs[2] == conformal_quantile(sc, ALPHA)
    gt, stt, rt = draw([(0.5, 100), (3.0, 100)], days=100)
    qg = calibrate(sc, g, ALPHA, "pooled")
    for k in (0, 1):
        m = stt == k
        assert 0.87 <= np.mean(np.abs(rt[m]) <= qs[k]) <= 0.93
    assert np.mean(np.abs(rt[stt == 1]) <= qg) < 0.85
