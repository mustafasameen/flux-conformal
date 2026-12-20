"""Split-conformal calibration for grouped (site-level) data."""
from __future__ import annotations

import numpy as np

_TOL = 1e-9


def conformal_quantile(scores, alpha, weights=None, w_test=None) -> float:
    """Finite-sample conformal quantile of nonconformity scores.

    Unweighted: the ceil((n+1)(1-alpha))-th smallest score; inf if that rank > n.
    Weighted (weights >= 0, any scale): the test point is one extra unit of mass
    w_test at +inf, and q = inf{s : sum_{s_i<=s} w_i / (sum_i w_i + w_test) >= 1-alpha}.
    w_test is in the same units as weights (default: mean of weights); only the
    ratio w/w_test matters, so no rescaling of weights is needed. Returns inf if
    no score reaches the level.
    """
    s = np.asarray(scores, dtype=float)
    n = s.size
    if n == 0:
        return np.inf
    if weights is None:
        k = int(np.ceil((n + 1) * (1 - alpha) - _TOL))
        return np.inf if k > n else float(np.sort(s)[max(k, 1) - 1])
    w = np.asarray(weights, dtype=float)
    if w.shape != s.shape:
        raise ValueError("weights and scores must have the same shape")
    if np.any(w < 0):
        raise ValueError("weights must be non-negative")
    wt = float(w.mean()) if w_test is None else float(w_test)
    order = np.argsort(s, kind="stable")
    cum = np.cumsum(w[order]) / (w.sum() + wt)
    idx = np.nonzero(cum >= (1 - alpha) - _TOL)[0]
    return np.inf if idx.size == 0 else float(s[order][idx[0]])


def site_equal_weights(groups) -> np.ndarray:
    """Weight 1/n_days(site) per row, so each site has total weight 1.

    Pools the per-site score CDFs equally (Dunn, Wasserman & Ramdas 2023, JASA,
    doi:10.1080/01621459.2022.2060112); the new test site then has w_test = 1.
    """
    g = np.asarray(groups)
    _, inv, counts = np.unique(g, return_inverse=True, return_counts=True)
    return 1.0 / counts[inv]


def calibrate(scores, groups, alpha, method, rng=None) -> float:
    """Calibrated quantile; method in {"pooled", "site_equal", "subsample"}."""
    s = np.asarray(scores, dtype=float)
    g = np.asarray(groups)
    if method == "pooled":
        return conformal_quantile(s, alpha)
    if method == "site_equal":
        return conformal_quantile(s, alpha, weights=site_equal_weights(g), w_test=1.0)
    if method == "subsample":
        if rng is None:
            raise ValueError("subsample requires rng")
        order = np.argsort(g, kind="stable")
        gs = g[order]
        starts = np.r_[0, np.nonzero(gs[1:] != gs[:-1])[0] + 1]
        ends = np.r_[starts[1:], gs.size]
        pick = starts + np.floor(rng.random(starts.size) * (ends - starts)).astype(int)
        return conformal_quantile(s[order][pick], alpha)
    raise ValueError(f"unknown method {method!r}")


def residual_scores(y, yhat):
    """Absolute residuals |y - yhat|."""
    return np.abs(np.asarray(y, dtype=float) - np.asarray(yhat, dtype=float))


def residual_interval(yhat, q):
    """(yhat - q, yhat + q)."""
    yhat = np.asarray(yhat, dtype=float)
    return yhat - q, yhat + q


def cqr_scores(y, qlo, qhi):
    """CQR score max(qlo - y, y - qhi) (Romano, Patterson & Candes 2019)."""
    y = np.asarray(y, dtype=float)
    return np.maximum(np.asarray(qlo, dtype=float) - y, y - np.asarray(qhi, dtype=float))


def cqr_interval(qlo, qhi, q):
    """(qlo - q, qhi + q)."""
    return np.asarray(qlo, dtype=float) - q, np.asarray(qhi, dtype=float) + q


def normalized_scores(y, yhat, sigma):
    """|y - yhat| / sigma."""
    return np.abs(np.asarray(y, dtype=float) - np.asarray(yhat, dtype=float)) / np.asarray(sigma, dtype=float)


def normalized_interval(yhat, sigma, q):
    """(yhat - q*sigma, yhat + q*sigma)."""
    yhat = np.asarray(yhat, dtype=float)
    half = q * np.asarray(sigma, dtype=float)
    return yhat - half, yhat + half


def mondrian_calibrate(scores, groups, strata, alpha, method, min_sites=5, rng=None):
    """Per-stratum quantiles; strata with < min_sites distinct sites use the global one.

    Returns (dict stratum -> q, dict stratum -> used_fallback).
    """
    s = np.asarray(scores, dtype=float)
    g = np.asarray(groups)
    st = np.asarray(strata)
    q_global = calibrate(s, g, alpha, method, rng)
    qs, fb = {}, {}
    for k in np.unique(st):
        m = st == k
        if np.unique(g[m]).size < min_sites:
            qs[k], fb[k] = q_global, True
        else:
            qs[k], fb[k] = calibrate(s[m], g[m], alpha, method, rng), False
    return qs, fb
