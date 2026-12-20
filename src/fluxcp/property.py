"""Stage 03f-A: leave-one-calibration-tower-out property check for locality rules.

Calibration towers only. For each tower j, a rule computes a threshold q_hat_j from the OTHER towers' out-of-site CQR scores;
the check asks whether q_hat_j tracks the tower's own 90% score quantile (Spearman) and whether it lowers the leave-one-tower-out
coverage deficit against a uniform threshold with the same mean floored width.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import conformal as cf

ALPHA = 0.10
LEVEL = 1 - ALPHA
N_MID = 50          # mid-point quantiles per tower for the QR rules (tower-equal mass)
KNN = (10, 20)
ESS_T = (20, 40, 80)


class CalTowers:
    """Calibration rows grouped by tower: scores s, raw CQR widths wraw = q95 - q05 (crossing-sorted)."""

    def __init__(self, site, s, wraw):
        site = np.asarray(site)
        self.s = np.asarray(s, float)
        self.wraw = np.asarray(wraw, float)
        self.ids, self.codes, counts = np.unique(site, return_inverse=True, return_counts=True)
        self.K = len(self.ids)
        self.N = counts.astype(float)
        self.rows = [np.nonzero(self.codes == k)[0] for k in range(self.K)]
        self.q_own = np.array([float(np.quantile(self.s[r], LEVEL)) for r in self.rows])
        p = (np.arange(N_MID) + 0.5) / N_MID
        self.mid = np.vstack([np.quantile(self.s[r], p) for r in self.rows])  # K x N_MID

    def hcp_q(self, w, w_test):
        """HCP threshold with tower weights w (length K, w_j = 0 for the left-out tower) and test mass w_test."""
        dayw = (np.asarray(w, float) / self.N)[self.codes]
        return cf.conformal_quantile(self.s, ALPHA, weights=dayw, w_test=float(w_test))

    def coverage(self, q_by_tower):
        """Per-tower coverage 1{s <= q_j} averaged over the tower's days (floored scoring: an inverted interval never covers)."""
        q = np.asarray(q_by_tower, float)
        return np.array([float(np.mean(self.s[r] <= q[k])) for k, r in enumerate(self.rows)])

    def mean_floored_width(self, q_by_tower):
        q = np.asarray(q_by_tower, float)
        return float(np.mean([np.mean(np.maximum(0.0, self.wraw[r] + 2 * q[k])) for k, r in enumerate(self.rows)]))


def kish_ess(beta):
    beta = np.asarray(beta, float)
    s2 = float((beta ** 2).sum())
    return float(beta.sum() ** 2 / s2) if s2 > 0 else 0.0


def gaussian(d, b):
    return np.exp(-(np.asarray(d, float) ** 2) / (2.0 * b ** 2)) if b > 0 else (np.asarray(d) == 0).astype(float)


def bandwidth_knn(d_other, k):
    return float(np.sort(d_other)[min(k, len(d_other)) - 1])


def bandwidth_ess(d_other, target, iters=80):
    """Bisection on log b so that the Kish ESS of the Gaussian weights over the other towers equals `target`."""
    d = np.asarray(d_other, float)
    pos = d[d > 0]
    lo = np.log(pos.min() * 1e-3) if pos.size else -10.0
    hi = np.log(max(d.max(), 1e-12) * 1e3)
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if kish_ess(gaussian(d, np.exp(mid))) < target:
            lo = mid
        else:
            hi = mid
    return float(np.exp(hi))


def rule_g0(T):
    q = np.empty(T.K)
    for j in range(T.K):
        w = np.ones(T.K)
        w[j] = 0.0
        q[j] = T.hcp_q(w, 1.0)
    return q, {"n_inf": int(np.isinf(q).sum())}


def rule_kernel(T, D, strength):
    """D: K x K distance matrix in the rule's space (towers in T.ids order). strength: ('knn', k) or ('ess', target)."""
    q = np.empty(T.K)
    ess, bw = np.empty(T.K), np.empty(T.K)
    for j in range(T.K):
        other = np.arange(T.K) != j
        d = D[j, other]
        b = bandwidth_knn(d, strength[1]) if strength[0] == "knn" else bandwidth_ess(d, strength[1])
        beta = gaussian(d, b)
        w = np.zeros(T.K)
        w[other] = beta
        q[j] = T.hcp_q(w, 1.0)
        ess[j], bw[j] = kish_ess(beta), b
    return q, {"n_inf": int(np.isinf(q).sum()), "median_ess": float(np.median(ess)), "median_b": float(np.median(bw))}


def rule_qr(T, Phi):
    """Linear 0.90 quantile regression of the scores on tower features Phi (K x p, no intercept column; intercept fitted),
    each other tower represented by its N_MID mid-point score quantiles at weight 1/N_MID; q_hat_j = fitted value at Phi_j."""
    from sklearn.linear_model import QuantileRegressor
    Phi = np.asarray(Phi, float)
    q = np.empty(T.K)
    for j in range(T.K):
        other = np.nonzero(np.arange(T.K) != j)[0]
        X = np.repeat(Phi[other], N_MID, axis=0)
        y = T.mid[other].reshape(-1)
        m = QuantileRegressor(quantile=LEVEL, alpha=0.0, fit_intercept=True, solver="highs")
        m.fit(X, y, sample_weight=np.full(y.size, 1.0 / N_MID))
        q[j] = float(m.predict(Phi[j:j + 1])[0])
    return q, {"n_inf": 0}


def width_matched_constant(T, q_rule, tol=1e-12):
    """Constant c with T.mean_floored_width(c for every tower) == T.mean_floored_width(q_rule), by bisection."""
    target = T.mean_floored_width(q_rule)
    lo = -np.max(T.wraw) - 1.0
    hi = max(float(np.max(q_rule)), 0.0) + 1.0
    while T.mean_floored_width(np.full(T.K, hi)) < target:
        hi *= 2
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if T.mean_floored_width(np.full(T.K, mid)) < target:
            lo = mid
        else:
            hi = mid
        if hi - lo < tol:
            break
    c = 0.5 * (lo + hi)
    return c, abs(T.mean_floored_width(np.full(T.K, c)) - target), target


def deficit_per_tower(cov):
    return np.maximum(0.0, LEVEL - np.asarray(cov, float))


def spearman(a, b):
    ra = pd.Series(a).rank().to_numpy()
    rb = pd.Series(b).rank().to_numpy()
    if np.std(ra) == 0 or np.std(rb) == 0:
        return 0.0
    return float(np.corrcoef(ra, rb)[0, 1])


def boot_stats(q_hat, q_own, d_rule, d_wm, n_boot=4000, seed=0):
    rng = np.random.default_rng(seed)
    K = len(q_own)
    rho, con = np.empty(n_boot), np.empty(n_boot)
    diff = np.asarray(d_rule) - np.asarray(d_wm)
    for i in range(n_boot):
        ix = rng.integers(0, K, K)
        rho[i] = spearman(q_hat[ix], q_own[ix])
        con[i] = diff[ix].mean()
    return (np.percentile(rho, [2.5, 97.5]), np.percentile(con, [2.5, 97.5]))


def evaluate_rule(T, q_hat, fallback_q, n_boot=4000, seed=0):
    """Score one rule. Infinite thresholds fall back to the site-equal threshold of that tower (counted)."""
    q = np.where(np.isfinite(q_hat), q_hat, fallback_q)
    cov = T.coverage(q)
    c, err, target_w = width_matched_constant(T, q)
    cov_wm = T.coverage(np.full(T.K, c))
    d_r, d_w = deficit_per_tower(cov), deficit_per_tower(cov_wm)
    rho = spearman(q, T.q_own)
    (rlo, rhi), (clo, chi) = boot_stats(q, T.q_own, d_r, d_w, n_boot, seed)
    out = {"rho": rho, "rho_lo": rlo, "rho_hi": rhi, "D_rule": float(d_r.mean()), "D_wm": float(d_w.mean()),
           "contrast": float(d_r.mean() - d_w.mean()), "con_lo": clo, "con_hi": chi, "mean_width": target_w,
           "wm_c": c, "wm_abs_err": err, "n_fallback": int((~np.isfinite(q_hat)).sum())}
    out["pass"] = bool(rlo > 0 and chi < 0)
    return out, q, cov, cov_wm
