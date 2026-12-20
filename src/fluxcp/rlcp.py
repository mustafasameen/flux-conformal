"""Randomly localized conformal prediction at tower level and width-matched controls (, stage 03d).

RLCP: Hore and Barber (JRSSB 2025), kernel centred at a random point x~ ~ N(x_j, h^2 I) with the smoothing of their App B.
Towers are 3-D points on a sphere of radius 6371 km (chord distance). The guarantee is for exchangeable points; towers as
groups with site-equal masses is an unproved combination (references/notes_localized_conformal.md).
"""
from __future__ import annotations

import numpy as np

from . import conformal as cf
from .controls import _TOL, _raw

R_EARTH = 6371.0


def sphere_xyz(lat, lon):
    """(n, 3) Cartesian coordinates in km on a sphere of radius 6371."""
    p, l = np.radians(np.atleast_1d(np.asarray(lat, dtype=float))), np.radians(np.atleast_1d(np.asarray(lon, dtype=float)))
    return R_EARTH * np.stack([np.cos(p) * np.cos(l), np.cos(p) * np.sin(l), np.sin(p)], axis=1)


def _median_ess(d2, h):
    """Median over points i of (sum_{k!=i} H_ik)^2 / sum_{k!=i} H_ik^2, H = exp(-d^2 / 2h^2).
    The ratio is invariant to a per-row constant, so each row is shifted by its smallest off-diagonal d^2 (no underflow)."""
    n = d2.shape[0]
    off = ~np.eye(n, dtype=bool)
    D = d2[off].reshape(n, n - 1)
    H = np.exp(-(D - D.min(axis=1, keepdims=True)) / (2.0 * h * h))
    return float(np.median(H.sum(axis=1) ** 2 / (H ** 2).sum(axis=1)))


def kish_bandwidth(xyz_nontest, target_ess=20.0, rel_tol=1e-12, max_iter=300):
    """One h (km) so that the median Kish effective number of the other towers equals target_ess.
    Bisection on log h until the bracket's relative width is below rel_tol (the median is continuous and nondecreasing
    in h). Uses non-test tower locations only. Raises if target_ess >= n - 1 (unreachable)."""
    X = np.asarray(xyz_nontest, dtype=float)
    n = X.shape[0]
    if target_ess >= n - 1 or target_ess <= 1:
        raise ValueError(f"target_ess={target_ess} unreachable with {n} towers")
    d2 = ((X[:, None, :] - X[None, :, :]) ** 2).sum(axis=2)
    lo, hi = np.log(1e-3), np.log(1e6)
    for _ in range(max_iter):
        mid = 0.5 * (lo + hi)
        if _median_ess(d2, np.exp(mid)) < target_ess:
            lo = mid
        else:
            hi = mid
        if hi - lo < rel_tol:
            break
    return float(np.exp(0.5 * (lo + hi)))


def _scores(calib, score):
    if score == "residual":
        return cf.residual_scores(calib["y"], calib["xgb_mean"])
    if score == "cqr_qrf":
        clo, chi = _raw("qrf_q05", "qrf_q95", calib)
        return cf.cqr_scores(calib["y"], clo, chi)
    raise ValueError(score)


def _intervals_from_q(test, q, score):
    if score == "residual":
        return cf.residual_interval(test["xgb_mean"].to_numpy(float), q)
    tlo, thi = _raw("qrf_q05", "qrf_q95", test)
    return cf.cqr_interval(tlo, thi, q)


def rlcp_intervals(calib, test, sites, alpha=0.10, score="residual", h=1000.0, seed=0, force_U=None):
    """Tower-level RLCP with smoothing. Per test tower j (sorted site_id order), from ONE default_rng(seed):
    Z ~ N(0, I_3) then U ~ Unif(0,1); x~ = x_j + h Z. Calibration tower k has u_k = exp(-||x_k - x~||^2 / 2h^2), the test
    tower u_t = exp(-||x_j - x~||^2 / 2h^2); computed as ratios u_k/u_t (exact, no overflow) so h = inf gives equal masses.
    Tower k's mass u_k/(sum u + u_t) is spread over its days; w_t = u_t/(sum u + u_t). Threshold = smallest calibration score
    whose cumulative mass >= 1 - alpha - (1 - U) w_t - tol; if unreachable, cf.calibrate(..., 'site_equal') (counted).
    Returns (lo, hi, info). force_U fixes U (U = 1 recovers the unsmoothed level); the draw is still consumed."""
    sc = _scores(calib, score)
    coords = sites.drop_duplicates("site_id").set_index("site_id")[["tower_lat", "tower_lon"]]
    csite = calib["site_id"].to_numpy()
    usites, codes, counts = np.unique(csite, return_inverse=True, return_counts=True)
    xc = sphere_xyz(coords.loc[usites, "tower_lat"].to_numpy(float), coords.loc[usites, "tower_lon"].to_numpy(float))
    order = np.argsort(sc, kind="stable")
    s_sorted = sc[order]
    q_fallback = cf.calibrate(sc, csite, alpha, "site_equal")
    tsite = test["site_id"].to_numpy()
    rng = np.random.default_rng(seed)
    q_of, w_of, u_of, fb = {}, {}, {}, []
    with np.errstate(over="ignore", invalid="ignore"):
        for j in sorted(set(tsite)):
            xj = sphere_xyz(coords.loc[j, "tower_lat"], coords.loc[j, "tower_lon"])[0]
            z = rng.standard_normal(3)
            u = float(rng.random())
            if force_U is not None:
                u = float(force_U)
            a = xc - xj
            r = np.exp((a @ z) / h - (a * a).sum(axis=1) / (2.0 * h * h))
            wrow = (r / counts)[codes]
            total = wrow.sum()
            w_t = 1.0 / (total + 1.0)
            level = (1 - alpha) - (1 - u) * w_t - _TOL
            cum = np.cumsum(wrow[order]) / (total + 1.0)
            idx = np.nonzero(cum >= level)[0]
            if idx.size == 0:
                q_of[j] = q_fallback
                fb.append(j)
            else:
                q_of[j] = float(s_sorted[idx[0]])
            w_of[j], u_of[j] = float(w_t), u
    q = np.array([q_of[j] for j in tsite], dtype=float)
    lo, hi = _intervals_from_q(test, q, score)
    return lo, hi, {"h": float(h), "score": score, "seed": seed, "n_towers": len(q_of), "n_fallback": len(fb),
                    "fallback_towers": fb, "w_t": w_of, "U": u_of, "q_by_tower": q_of, "q_unweighted": q_fallback}


def _tower_mean_width(w, codes, n):
    return float((np.bincount(codes, weights=w, minlength=n) / np.bincount(codes, minlength=n)).mean())


def width_matched(test, target_mean_width, score, sites_col="site_id"):
    """Uniform control: one constant c with the site-weighted mean width (mean over test towers of the tower's mean daily
    width, widths floored at 0) equal to target_mean_width to 1e-9. Residual: xgb_mean +/- c. CQR: [q05 - c, q95 + c].
    Uses test predictions only, never test responses. A negative-width row collapses to its centre. Returns (lo, hi, c)."""
    _, codes = np.unique(test[sites_col].to_numpy(), return_inverse=True)
    n = int(codes.max()) + 1
    if score == "residual":
        mu = test["xgb_mean"].to_numpy(float)
        base_lo, base_hi = mu, mu
    elif score == "cqr_qrf":
        base_lo, base_hi = _raw("qrf_q05", "qrf_q95", test)
    else:
        raise ValueError(score)
    w0 = base_hi - base_lo

    def f(c):
        return _tower_mean_width(np.maximum(w0 + 2.0 * c, 0.0), codes, n)

    if target_mean_width < 0:
        raise ValueError("target width must be >= 0")
    lo = -0.5 * float(w0.max()) - 1.0  # f(lo) = 0 <= target
    hi = max(1.0, float(target_mean_width))
    while f(hi) < target_mean_width:
        hi *= 2.0
    for _ in range(300):
        mid = 0.5 * (lo + hi)
        if mid == lo or mid == hi:
            break
        if f(mid) < target_mean_width:
            lo = mid
        else:
            hi = mid
    c = 0.5 * (lo + hi)
    wid = w0 + 2.0 * c
    keep = wid >= 0
    mid_pt = 0.5 * (base_lo + base_hi)
    lo_i = np.where(keep, base_lo - c, mid_pt)
    hi_i = np.where(keep, base_hi + c, mid_pt)
    return lo_i, hi_i, float(c)
