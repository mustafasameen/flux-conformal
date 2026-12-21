"""Stage 06b (, A2 / A2b / A4): persistence of tower-level coverage failure and magnitude vs targeting.

Pure functions, no file I/O. Score s = max(q05 - y, y - q95); coverage under threshold c is mean(s <= c) (stage 03f's convention);
q_own is the empirical 0.9 quantile of a tower's scores (method 'higher').
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.stats import rankdata

LEVEL = 0.90
MIN_Q_DAYS = 15
MIN_QUARTERS = 3
N_BOOT = 4000
MIN_DAYS_GRID = (60, 100, 150)
LABELS = ((0.3, "weak"), (0.6, "moderate"))


# ------------------------------------------------------------------ blocks and quarters
def make_blocks(years, months, s):
    """Split one tower's record into early / late blocks of whole calendar years (first floor(n/2) years early).
    Returns dict(blk, quarter, s, n_years, ok_years); blk is -1 everywhere when the tower has < 2 calendar years."""
    years = np.asarray(years, int)
    months = np.asarray(months, int)
    s = np.asarray(s, float)
    uy = np.unique(years)
    n = len(uy)
    if n < 2:
        blk = np.full(len(s), -1)
    else:
        early = uy[: n // 2].tolist()
        blk = np.where(np.isin(years, early), 0, 1)
    return {"blk": blk, "quarter": (months - 1) // 3 + 1, "s": s, "n_years": int(n), "ok_years": bool(n >= 2)}


def keep_quarters(B, min_q_days=MIN_Q_DAYS, min_quarters=MIN_QUARTERS):
    """Calendar quarters (1-4) with >= min_q_days QC days in BOTH blocks; None if fewer than min_quarters qualify."""
    if not B["ok_years"]:
        return None
    ok = [q for q in (1, 2, 3, 4)
          if ((B["blk"] == 0) & (B["quarter"] == q)).sum() >= min_q_days and ((B["blk"] == 1) & (B["quarter"] == q)).sum() >= min_q_days]
    return ok if len(ok) >= min_quarters else None


def block_counts(B):
    return int((B["blk"] == 0).sum()), int((B["blk"] == 1).sum())


def weighted_quantile_higher(x, w, level=LEVEL):
    """Weighted analogue of numpy's method='higher': with sorted values, element i has u_i = (cw_i - w_i) / (1 - w_i) (cw cumulative
    normalised weight); the answer is the first element with u_i >= level. Equal weights reduce exactly to np.quantile(..., 'higher')."""
    x = np.asarray(x, float)
    w = np.asarray(w, float)
    o = np.argsort(x, kind="stable")
    x, w = x[o], w[o] / w.sum()
    cw = np.cumsum(w)
    den = np.where(w < 1.0, 1.0 - w, 1.0)
    u = (cw - w) / den
    i = np.nonzero(u >= level - 1e-12)[0]
    return float(x[i[0]] if i.size else x[-1])


def _sel(B, block, quarters):
    m = B["blk"] == block
    if quarters is not None:
        m &= np.isin(B["quarter"], quarters)
    return m


def block_coverage(B, block, c, quarters=None):
    """Coverage of block `block` under threshold c. quarters=None: all days (chronological); else equal-weight mean of the
    per-quarter coverage rates over `quarters` (standardised)."""
    m = _sel(B, block, quarters)
    if not m.any():
        return np.nan
    if quarters is None:
        return float(np.mean(B["s"][m] <= c))
    return float(np.mean([np.mean(B["s"][m & (B["quarter"] == q)] <= c) for q in quarters]))


def block_qown(B, block, quarters=None):
    """q_own of block `block`: plain 0.9 quantile ('higher') or, standardised, the quarter-weighted score distribution
    (every kept quarter carries equal total weight)."""
    m = _sel(B, block, quarters)
    if not m.any():
        return np.nan
    if quarters is None:
        return float(np.quantile(B["s"][m], LEVEL, method="higher"))
    qs = B["quarter"][m]
    cnt = {q: (qs == q).sum() for q in quarters}
    w = np.array([1.0 / (len(quarters) * cnt[q]) for q in qs])
    return weighted_quantile_higher(B["s"][m], w)


def tower_summary(B, c, quarters):
    """All A2 per-tower quantities for one tower. c = the tower's coverage threshold (LOTO G0 for calibration towers, 0 for the
    A9 test towers). *_std are NaN when the tower has < 3 qualifying quarters."""
    ne, nl = block_counts(B)
    out = {"n_years": B["n_years"], "n_early": ne, "n_late": nl, "n_quarters_ok": 0 if quarters is None else len(quarters)}
    for tag, qs in (("chr", None), ("std", quarters)):
        for blk, name in ((0, "early"), (1, "late")):
            if not B["ok_years"] or (tag == "std" and quarters is None):
                out[f"cov_{name}_{tag}"] = np.nan
                out[f"qown_{name}_{tag}"] = np.nan
            else:
                out[f"cov_{name}_{tag}"] = block_coverage(B, blk, c, qs)
                out[f"qown_{name}_{tag}"] = block_qown(B, blk, qs)
    return out


def eligible(summary, min_days, std=True):
    """Tower is in the A2 population at day threshold min_days: >= 2 calendar years, >= min_days QC days in each block, and (std) >= 3
    qualifying quarters."""
    if summary["n_years"] < 2 or summary["n_early"] < min_days or summary["n_late"] < min_days:
        return False
    return (summary["n_quarters_ok"] >= MIN_QUARTERS) if std else True


# ------------------------------------------------------------------ Spearman and bootstraps
def spearman(a, b):
    ra, rb = rankdata(a), rankdata(b)
    if np.std(ra) == 0 or np.std(rb) == 0:
        return 0.0
    return float(np.corrcoef(ra, rb)[0, 1])


def _rho_rows(X, Y):
    """Spearman for each row pair of X, Y (n_boot x n); constant rows give 0."""
    rx, ry = rankdata(X, axis=1), rankdata(Y, axis=1)
    rx = rx - rx.mean(axis=1, keepdims=True)
    ry = ry - ry.mean(axis=1, keepdims=True)
    den = np.sqrt((rx ** 2).sum(1) * (ry ** 2).sum(1))
    return np.where(den > 0, (rx * ry).sum(1) / np.where(den > 0, den, 1.0), 0.0)


def label(rho):
    for hi, name in LABELS:
        if rho < hi:
            return name
    return "strong"


def reading(rho, lo, hi):
    """Registered reading: falsifier if CI upper < 0.3; detected if CI lower > 0; inconclusive if the CI spans 0."""
    if hi < 0.3:
        return "falsifier: CI upper < 0.3"
    if lo > 0:
        return f"persistence detected ({label(rho)})"
    return "inconclusive (CI spans 0)"


def spearman_boot(x, y, n_boot=N_BOOT, seed=0, clusters=None):
    """Spearman rho with a tower-bootstrap 95% percentile CI and, if `clusters` (integer code per tower) is given, a cluster-bootstrap
    CI (clusters resampled, all their towers taken). Returns dict(rho, lo, hi, clo, chi, n)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    n = len(x)
    out = {"n": n, "rho": spearman(x, y) if n > 2 else np.nan, "lo": np.nan, "hi": np.nan, "clo": np.nan, "chi": np.nan}
    if n < 5:
        return out
    idx = np.random.default_rng(seed).integers(0, n, (n_boot, n))
    r = _rho_rows(x[idx], y[idx])
    out["lo"], out["hi"] = (float(v) for v in np.percentile(r, [2.5, 97.5]))
    if clusters is not None:
        codes = np.asarray(clusters)
        nc = int(codes.max()) + 1
        members = [np.nonzero(codes == c)[0] for c in range(nc)]
        draws = np.random.default_rng(seed + 1).integers(0, nc, (n_boot, nc))
        rr = np.empty(n_boot)
        for b in range(n_boot):
            ii = np.concatenate([members[c] for c in draws[b]])
            rr[b] = spearman(x[ii], y[ii]) if len(ii) > 2 else np.nan
        out["clo"], out["chi"] = (float(v) for v in np.nanpercentile(rr, [2.5, 97.5]))
    return out


def worst_quartile_contrast(cov_early, cov_late, level=LEVEL, n_boot=N_BOOT, seed=0):
    """Late deficit of the worst early quartile (lowest early coverage, <= its 25th percentile) minus that of the other towers,
    with a tower-bootstrap 95% CI (the quartile is re-drawn inside each resample)."""
    ce, cl = np.asarray(cov_early, float), np.asarray(cov_late, float)
    d = np.maximum(0.0, level - cl)

    def stat(e, dd):
        w = e <= np.quantile(e, 0.25)
        return float(dd[w].mean() - dd[~w].mean()) if w.any() and (~w).any() else np.nan

    est = stat(ce, d)
    n = len(ce)
    idx = np.random.default_rng(seed).integers(0, n, (n_boot, n))
    bs = np.array([stat(ce[i], d[i]) for i in idx])
    lo, hi = np.nanpercentile(bs, [2.5, 97.5])
    w = ce <= np.quantile(ce, 0.25)
    return {"est": est, "lo": float(lo), "hi": float(hi), "late_def_worst": float(d[w].mean()), "late_def_rest": float(d[~w].mean())}


# ------------------------------------------------------------------ A2b
def knn_mean(vals, D, k=10):
    """Mean of vals over the k nearest OTHER towers (distance matrix D, towers in the same order as vals)."""
    n = len(vals)
    out = np.empty(n)
    for i in range(n):
        d = np.asarray(D[i], float).copy()
        d[i] = np.inf
        nn = np.argsort(d, kind="stable")[: min(k, n - 1)]
        out[i] = float(np.mean(vals[nn]))
    return out


def global_median_other(vals):
    v = np.asarray(vals, float)
    return np.array([float(np.median(np.delete(v, i))) for i in range(len(v))])


def a2b_predictors(q_early, D_geo, D_space, k=10):
    """Predictors of late q_own for each tower from the EARLY q_own of the other towers: own, geo kNN, predictor-space kNN, global median."""
    q = np.asarray(q_early, float)
    return {"own": q.copy(), "geo_knn10": knn_mean(q, D_geo, k), "space_knn10": knn_mean(q, D_space, k),
            "global_median": global_median_other(q)}


PAIRS = (("own", "global_median"), ("own", "geo_knn10"), ("own", "space_knn10"), ("geo_knn10", "global_median"),
         ("space_knn10", "global_median"), ("geo_knn10", "space_knn10"))


def a2b_scores(q_late, preds, n_boot=N_BOOT, seed=0):
    """MAE and Spearman of each predictor against late q_own, plus paired tower-bootstrap 95% CIs of the differences
    (A - B) for PAIRS (shared resamples; predictors are held at their full-sample values inside a resample).
    Returns (list of per-predictor dicts, list of per-pair dicts)."""
    y = np.asarray(q_late, float)
    n = len(y)
    idx = np.random.default_rng(seed).integers(0, n, (n_boot, n))
    yb = y[idx]
    mae_b, rho_b, rows = {}, {}, []
    for name, p in preds.items():
        p = np.asarray(p, float)
        mae_b[name] = np.abs(p[idx] - yb).mean(axis=1)
        rho_b[name] = _rho_rows(p[idx], yb)
        rows.append({"predictor": name, "n": n, "mae": float(np.mean(np.abs(p - y))), "spearman": spearman(p, y)})
    mae = {r["predictor"]: r["mae"] for r in rows}
    rho = {r["predictor"]: r["spearman"] for r in rows}
    pairs = []
    for a, b in PAIRS:
        for stat, est, bs in (("mae", mae, mae_b), ("spearman", rho, rho_b)):
            d = bs[a] - bs[b]
            lo, hi = np.percentile(d, [2.5, 97.5])
            pairs.append({"a": a, "b": b, "stat": stat, "diff": est[a] - est[b], "lo": float(lo), "hi": float(hi)})
    return rows, pairs


# ------------------------------------------------------------------ A4
def cov_by_threshold(scores_by_tower, q):
    """Per-tower coverage mean(s <= q_j) for a vector of thresholds q (one per tower)."""
    return np.array([float(np.mean(s <= q[k])) for k, s in enumerate(scores_by_tower)])


def deficit_matrix(scores_by_tower, thresholds):
    """C[i, j] = deficit max(0, 0.9 - coverage) of tower i under threshold j."""
    th = np.asarray(thresholds, float)
    C = np.empty((len(scores_by_tower), len(th)))
    for i, s in enumerate(scores_by_tower):
        ss = np.sort(s)
        cov = np.searchsorted(ss, th, side="right") / len(ss)
        C[i] = np.maximum(0.0, LEVEL - cov)
    return C


def best_assignment(scores_by_tower, thresholds):
    """Linear assignment of the threshold multiset to towers minimising total per-tower deficit. Returns (assigned thresholds in tower
    order, mean deficit, identity mean deficit)."""
    th = np.asarray(thresholds, float)
    C = deficit_matrix(scores_by_tower, th)
    r, c = linear_sum_assignment(C)
    assigned = np.empty(len(th))
    assigned[r] = th[c]
    return assigned, float(C[r, c].mean()), float(np.diag(C).mean())


def mean_floored_width(wraw_by_tower, q):
    """Site-weighted mean of the floored width max(0, w_raw + 2 q_j)."""
    return float(np.mean([np.mean(np.maximum(0.0, w + 2 * q[k])) for k, w in enumerate(wraw_by_tower)]))


def mean_deficit(cov):
    return float(np.mean(np.maximum(0.0, LEVEL - np.asarray(cov, float))))
