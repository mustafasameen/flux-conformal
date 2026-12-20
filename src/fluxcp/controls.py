"""Stage 03b: validity controls computed from stored stage-02 predictions.

Arms: S4/S5/S9 split conformal per fold, C4/C9 grouped CV+ with site-equal weights, A7 normalised residual,
A0w site-equal climatology. Plus a geographic-cluster bootstrap. No model is refitted; uses conformal.py and metrics.py.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import conformal as cf
from . import metrics as mt

_TOL = cf._TOL  # same tolerance as conformal_quantile
S_ARMS = ["S4", "S5", "S9"]
C_ARMS = ["C4", "C9"]


def _raw(a, b, d):
    """Crossing handling used by stage 03 (evaluate.build_arms.raw): sort the two quantile columns."""
    x, y_ = d[a].to_numpy(float), d[b].to_numpy(float)
    return np.minimum(x, y_), np.maximum(x, y_)


def _fit_str(preds):
    return preds["fit"].astype(str)


# ------------------------------------------------------------------ S arms: split conformal per fold
def split_per_fold(preds, sites, alpha=0.10):
    """S4 (residual), S5 (CQR lgb), S9 (CQR qrf). Per fold k: calibration = calib rows of fit k (fold k's own sites),
    test = test_fold rows of fit k. Returns (df with fold, site_id, date, y, lo_/hi_ per arm; dict fold -> q's)."""
    fit = _fit_str(preds)
    folds = sorted({f for f in fit[preds["role"] == "calib"].unique()}, key=lambda s: (len(s), s))
    parts, qinfo = [], {}
    for k in folds:
        cal = preds[(preds["role"] == "calib") & (fit == k)]
        te = preds[(preds["role"] == "test_fold") & (fit == k)]
        if not len(cal) or not len(te):
            raise ValueError(f"fold {k}: {len(cal)} calibration rows, {len(te)} test_fold rows")
        g = cal["site_id"].to_numpy()
        out = te[["site_id", "date", "y"]].reset_index(drop=True).copy()
        out.insert(0, "fold", k)
        q4 = cf.calibrate(cf.residual_scores(cal["y"], cal["xgb_mean"]), g, alpha, "site_equal")
        out["lo_S4"], out["hi_S4"] = cf.residual_interval(te["xgb_mean"].to_numpy(float), q4)
        qinfo[k] = {"S4": q4, "n_cal_sites": int(cal["site_id"].nunique())}
        for arm, (a, b) in (("S5", ("lgb_q05", "lgb_q95")), ("S9", ("qrf_q05", "qrf_q95"))):
            clo, chi = _raw(a, b, cal)
            q = cf.calibrate(cf.cqr_scores(cal["y"], clo, chi), g, alpha, "site_equal")
            tlo, thi = _raw(a, b, te)
            out[f"lo_{arm}"], out[f"hi_{arm}"] = cf.cqr_interval(tlo, thi, q)
            qinfo[k][arm] = q
        parts.append(out)
    return pd.concat(parts, ignore_index=True), qinfo


def bridge_per_fold(preds, qinfo):
    """B4/B5/B9: fold k's split threshold (the S arm's q, fit k's own calibration
    sites) applied to the FULL-fit test predictions. B vs S differs only in the test predictor, at the same calibration
    size (16-17 sites), which is the matched comparison for the full-fit construction. Same row keys as split_per_fold."""
    fit = _fit_str(preds)
    te = preds[(preds["role"] == "test") & (fit == "full")]
    if not len(te):
        raise ValueError("no full-fit test rows")
    parts = []
    for k, q in qinfo.items():
        out = te[["site_id", "date", "y"]].reset_index(drop=True).copy()
        out.insert(0, "fold", k)
        out["lo_B4"], out["hi_B4"] = cf.residual_interval(te["xgb_mean"].to_numpy(float), q["S4"])
        for arm, src, (a, b) in (("B5", "S5", ("lgb_q05", "lgb_q95")), ("B9", "S9", ("qrf_q05", "qrf_q95"))):
            tlo, thi = _raw(a, b, te)
            out[f"lo_{arm}"], out[f"hi_{arm}"] = cf.cqr_interval(tlo, thi, q[src])
        parts.append(out)
    return pd.concat(parts, ignore_index=True)


# ------------------------------------------------------------------ C arms: grouped CV+ with site-equal weights
def _fold_tables(scores, w, fold_codes, n_folds):
    """Per fold: scores sorted ascending and cumulative weights with a leading 0."""
    tabs = []
    for k in range(n_folds):
        m = fold_codes == k
        o = np.argsort(scores[m], kind="stable")
        r = scores[m][o]
        cw = np.r_[0.0, np.cumsum(w[m][o])]
        tabs.append((r, cw))
    return tabs


def _solve_upper(M, tabs, thr, total):
    """Smallest t with sum_k G_k(t - M[:,k]) >= thr, G_k(u) = sum of weights with score <= u. M: (n, K).
    Exact: bisection brackets the jump, then the answer is the smallest candidate M[:,k] + R above the bracket."""
    n, K = M.shape
    if total < thr:
        return np.full(n, np.inf)
    vmin = np.full(n, np.inf)
    vmax = np.full(n, -np.inf)
    for k, (r, _) in enumerate(tabs):
        if len(r):
            vmin = np.minimum(vmin, M[:, k] + r[0])
            vmax = np.maximum(vmax, M[:, k] + r[-1])

    def F(t):
        s = np.zeros(n)
        for k, (r, cw) in enumerate(tabs):
            s += cw[np.searchsorted(r, t - M[:, k], side="right")]
        return s

    lo, hi = vmin - 1.0, vmax.copy()
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if np.all((mid == lo) | (mid == hi)):
            break
        ok = F(mid) >= thr
        hi = np.where(ok, mid, hi)
        lo = np.where(ok, lo, mid)
    best = np.full(n, np.inf)
    for k, (r, _) in enumerate(tabs):
        if not len(r):
            continue
        idx = np.searchsorted(r, lo - M[:, k], side="right")
        cand = np.where(idx < len(r), M[:, k] + r[np.minimum(idx, len(r) - 1)], np.inf)
        best = np.minimum(best, cand)
    return best


def _cv_side(M, scores, w, fold_codes, n_folds, alpha, lower):
    """Upper = smallest t with weighted mass of {M_k(i) + S_i <= t} >= level (mass of the test point at +inf is 1);
    lower (mirror image) = largest t with mass of {M_k(i) - S_i >= t} >= level."""
    total = float(w.sum())
    thr = ((1 - alpha) - _TOL) * (total + 1.0)  # identical to conformal_quantile(w_test=1): cum >= (1-alpha) - tol
    tabs = _fold_tables(scores, w, fold_codes, n_folds)
    return -_solve_upper(-M, tabs, thr, total) if lower else _solve_upper(M, tabs, thr, total)


def cvplus(preds, sites=None, alpha=0.10):
    """Grouped CV+ (Barber et al. 2021) with site-equal weights for C4 (residual on xgb_mean) and C9 (CQR on qrf).
    Returns a frame in the order of the role=='test' rows with lo_C4, hi_C4, lo_C9, hi_C9."""
    fit = _fit_str(preds)
    cal = preds[preds["role"] == "calib"].copy()
    cal["_fit"] = fit[cal.index]
    folds = sorted(cal["_fit"].unique(), key=lambda s: (len(s), s))
    code = {f: i for i, f in enumerate(folds)}
    K = len(folds)
    per_site_folds = cal.groupby("site_id")["_fit"].nunique()
    if (per_site_folds > 1).any():
        raise ValueError("a calibration site appears in more than one fold")
    test = preds[preds["role"] == "test"].reset_index(drop=True)
    tf = preds[preds["role"] == "test_fold"].copy()
    tf["_fit"] = fit[tf.index]
    key = test[["site_id", "date"]]
    w = cf.site_equal_weights(cal["site_id"].to_numpy())
    fcode = cal["_fit"].map(code).to_numpy()

    def fold_matrix(col_fn):
        """(n_test, K) array of per-fold predictions aligned to the test rows."""
        cols = []
        for f in folds:
            sub = tf[tf["_fit"] == f]
            d = pd.DataFrame(col_fn(sub), index=pd.MultiIndex.from_frame(sub[["site_id", "date"]]))
            if d.index.has_duplicates:
                raise ValueError(f"fit {f}: duplicate (site_id, date) in test_fold rows")
            r = d.reindex(pd.MultiIndex.from_frame(key))
            if r.isna().any().any():
                raise ValueError(f"fit {f}: test_fold rows do not cover every test (site_id, date)")
            cols.append(r.to_numpy(float))
        return np.stack(cols, axis=-1)  # (n, ncol, K)

    out = test[["site_id", "date", "y"]].copy()
    # C4
    mu = fold_matrix(lambda s: {"mu": s["xgb_mean"].to_numpy(float)})[:, 0, :]
    R = cf.residual_scores(cal["y"], cal["xgb_mean"])
    out["lo_C4"] = _cv_side(mu, R, w, fcode, K, alpha, True)
    out["hi_C4"] = _cv_side(mu, R, w, fcode, K, alpha, False)
    # C9
    def qrf(s):
        lo_, hi_ = _raw("qrf_q05", "qrf_q95", s)
        return {"lo": lo_, "hi": hi_}
    Q = fold_matrix(qrf)
    clo, chi = _raw("qrf_q05", "qrf_q95", cal)
    E = cf.cqr_scores(cal["y"], clo, chi)
    # upper uses hi_k(x) + E_i; lower uses lo_k(x) - E_i
    out["lo_C9"] = _cv_side(Q[:, 0, :], E, w, fcode, K, alpha, True)
    out["hi_C9"] = _cv_side(Q[:, 1, :], E, w, fcode, K, alpha, False)
    return out


# ------------------------------------------------------------------ A7: normalised residual
def a7_intervals(calib, test, alpha=0.10, floor_frac=0.05):
    """Score |y - xgb_mean| / s, s = qrf_q95 - qrf_q05 floored at floor_frac * median(s over calibration rows)."""
    clo, chi = _raw("qrf_q05", "qrf_q95", calib)
    tlo, thi = _raw("qrf_q05", "qrf_q95", test)
    sc, st = chi - clo, thi - tlo
    floor = floor_frac * float(np.median(sc))
    sc, st = np.maximum(sc, floor), np.maximum(st, floor)
    q = cf.calibrate(cf.normalized_scores(calib["y"], calib["xgb_mean"], sc), calib["site_id"].to_numpy(),
                     alpha, "site_equal")
    lo, hi = cf.normalized_interval(test["xgb_mean"].to_numpy(float), st, q)
    return lo, hi, {"q": q, "floor": floor}


# ------------------------------------------------------------------ A0w: site-equal climatology
def _wquantile(y, site, ps):
    """Weighted inverted-CDF quantiles: each site mass 1; smallest t with weighted CDF >= p."""
    y = np.asarray(y, dtype=float)
    w = cf.site_equal_weights(np.asarray(site))
    o = np.argsort(y, kind="stable")
    ys, cum = y[o], np.cumsum(w[o]) / w.sum()
    res = []
    for p in ps:
        idx = np.nonzero(cum >= p - _TOL)[0]
        res.append(ys[idx[0]] if idx.size else ys[-1])
    return np.array(res)


def a0w_intervals(calib, test, lo_q=0.05, hi_q=0.95, min_cell=30):
    """Like evaluate.a0_intervals (cell = igbp x month with >= min_cell rows, else igbp, else global) but each
    calibration site has mass 1 within the group the quantile is taken over."""
    calib = calib.copy()
    test = test.copy()
    for d in (calib, test):
        if "month" not in d:
            d["month"] = pd.to_datetime(d["date"]).dt.month
    ps = (lo_q, hi_q)
    cell, ig = {}, {}
    for key, g in calib.groupby(["igbp", "month"]):
        cell[key] = (len(g), _wquantile(g["y"], g["site_id"], ps))
    for key, g in calib.groupby("igbp"):
        ig[key] = _wquantile(g["y"], g["site_id"], ps)
    glob = _wquantile(calib["y"], calib["site_id"], ps)
    lo, hi = np.empty(len(test)), np.empty(len(test))
    n_cell = n_igbp = n_glob = 0
    for i, (g_, m_) in enumerate(zip(test["igbp"].to_numpy(), test["month"].to_numpy())):
        c = cell.get((g_, m_))
        if c is not None and c[0] >= min_cell:
            q = c[1]; n_cell += 1
        elif g_ in ig:
            q = ig[g_]; n_igbp += 1
        else:
            q = glob; n_glob += 1
        lo[i], hi[i] = q
    return lo, hi, {"n_test_rows_cell": n_cell, "n_test_rows_igbp_fallback": n_igbp,
                    "n_test_rows_global_fallback": n_glob, "min_cell": min_cell}


# A8: geographically weighted HCP
A8_ARMS = {"A8": ("residual", 20), "A8_k10": ("residual", 10), "A8_k40": ("residual", 40),
           "A8q": ("cqr_qrf", 20), "A8q_k10": ("cqr_qrf", 10), "A8q_k40": ("cqr_qrf", 40),
           # A8u = A8's +inf mass with equal tower weights (locality control); A8g = A8's weights, no test mass
           "A8u": ("residual", 20, "uniform_matched"), "A8qu": ("cqr_qrf", 20, "uniform_matched"),
           "A8g": ("residual", 20, "no_test_mass"), "A8qg": ("cqr_qrf", 20, "no_test_mass")}
A8_MODES = ("hcp", "uniform_matched", "no_test_mass")


def geo_weighted_intervals(calib, test, sites, alpha=0.10, k_nn=20, score="residual", b_override=None, mode="hcp",
                           site_vectors=None):
    """Stage-03 construction (fold-fit calibration rows, full-fit test rows) with per-test-tower weights.
    Calibration tower s gets beta_js = exp(-d^2 / (2 b_j^2)), d = great-circle km, b_j = distance from test tower j to its
    k_nn-th nearest calibration tower; each of its days carries beta_js / N_s; the test point has mass 1 at +inf.
    Threshold = smallest t with weighted CDF >= 1 - alpha (conformal_quantile's convention). If it is +inf the tower uses
    the unweighted site-equal threshold (counted). Returns (lo, hi, info). b_override replaces b_j (tests).
    mode: "hcp" as above; "uniform_matched" gives every calibration tower beta = sum(beta)/K, so the
    calibration and +inf masses equal hcp's but sit equally on all towers; "no_test_mass" normalises over calibration only.
    site_vectors (A8e): a DataFrame indexed by site_id; distances become Euclidean in that space instead of great-circle km,
    with the same kernel and k-nearest bandwidth rule."""
    if mode not in A8_MODES:
        raise ValueError(mode)
    if score == "residual":
        sc = cf.residual_scores(calib["y"], calib["xgb_mean"])
    elif score == "cqr_qrf":
        clo, chi = _raw("qrf_q05", "qrf_q95", calib)
        sc = cf.cqr_scores(calib["y"], clo, chi)
    else:
        raise ValueError(score)
    coords = sites.drop_duplicates("site_id").set_index("site_id")[["tower_lat", "tower_lon"]]
    csite = calib["site_id"].to_numpy()
    usites, codes, counts = np.unique(csite, return_inverse=True, return_counts=True)
    order = np.argsort(sc, kind="stable")
    s_sorted = sc[order]
    level = (1 - alpha) - _TOL
    q_fallback = cf.calibrate(sc, csite, alpha, "site_equal")
    cl, co = coords.loc[usites, "tower_lat"].to_numpy(float), coords.loc[usites, "tower_lon"].to_numpy(float)
    tsite = test["site_id"].to_numpy()
    q_of, b_of, fb, sumbeta = {}, {}, [], {}
    if site_vectors is not None:
        V = site_vectors.astype(float)
        missing = sorted(set(usites) - set(V.index)) + sorted(set(tsite) - set(V.index))
        if missing:
            raise ValueError(f"site_vectors lacks {len(missing)} sites, e.g. {missing[:5]}")
        Vc = V.loc[usites].to_numpy()
    for j in dict.fromkeys(tsite):
        if site_vectors is None:
            d = _haversine_km(coords.loc[j, "tower_lat"], coords.loc[j, "tower_lon"], cl, co)
        else:
            d = np.sqrt(((Vc - V.loc[j].to_numpy()) ** 2).sum(axis=1))
        b = float(np.sort(d)[min(k_nn, len(d)) - 1]) if b_override is None else float(b_override)
        beta = np.exp(-(d ** 2) / (2.0 * b ** 2)) if b > 0 else (d == 0).astype(float)
        sumbeta[j] = float(beta.sum())
        if mode == "uniform_matched":
            beta = np.full(beta.shape, beta.sum() / beta.size)
        w = (beta / counts)[codes]
        cum = np.cumsum(w[order]) / (w.sum() + (0.0 if mode == "no_test_mass" else 1.0))
        idx = np.nonzero(cum >= level)[0]
        if idx.size == 0:
            q_of[j] = q_fallback
            fb.append(j)
        else:
            q_of[j] = float(s_sorted[idx[0]])
        b_of[j] = b
    q = np.array([q_of[j] for j in tsite], dtype=float)
    if score == "residual":
        lo, hi = cf.residual_interval(test["xgb_mean"].to_numpy(float), q)
    else:
        tlo, thi = _raw("qrf_q05", "qrf_q95", test)
        lo, hi = cf.cqr_interval(tlo, thi, q)
    return lo, hi, {"k_nn": k_nn, "score": score, "mode": mode, "space": "km" if site_vectors is None else "vector", "n_towers": len(q_of), "n_fallback": len(fb), "fallback_towers": fb,
                    "b_km": b_of, "sum_beta": sumbeta, "q_by_tower": q_of, "q_unweighted": q_fallback}


# ------------------------------------------------------------------ per-site metrics for the new arms
def per_site_arm(df, arm, alpha=0.10):
    """Per-site table (as evaluate.per_site_all) for one arm of a day-level frame."""
    lo, hi = f"lo_{arm}", f"hi_{arm}"
    t = mt.per_site_table(df, "site_id", "y", lo, hi)
    sc = {sid: mt.interval_score(g["y"], g[lo], g[hi], alpha) for sid, g in df.groupby("site_id", sort=True)}
    t["interval_score"] = t["site_id"].map(sc)
    t.insert(0, "arm", arm)
    return t


def per_site_folds(sdf, arm, alpha=0.10):
    """Per-site metrics computed fold by fold, then averaged over folds per site (rel_width recomputed)."""
    tabs = [per_site_arm(g, arm, alpha) for _, g in sdf.groupby("fold", sort=True)]
    allt = pd.concat(tabs, ignore_index=True)
    t = allt.groupby("site_id", sort=True).agg(
        n_days=("n_days", "first"), coverage=("coverage", "mean"), mean_width=("mean_width", "mean"),
        mean_abs_y=("mean_abs_y", "first"), interval_score=("interval_score", "mean"),
        n_folds=("coverage", "size")).reset_index()
    t["rel_width"] = np.where(t["mean_abs_y"] == 0, np.nan, t["mean_width"] / t["mean_abs_y"].replace(0, np.nan))
    t.insert(0, "arm", arm)
    return t.drop(columns="n_folds")[["arm", "site_id", "n_days", "coverage", "mean_width", "mean_abs_y",
                                      "rel_width", "interval_score"]]


# ------------------------------------------------------------------ geographic clusters and cluster bootstrap
def _haversine_km(lat1, lon1, lat2, lon2):
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dphi = p2 - p1
    dl = np.radians(lon2) - np.radians(lon1)
    a = np.sin(dphi / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * 6371.0088 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def geo_clusters(sites_df, site_ids, radius_km=50.0):
    """site_id -> cluster id: connected components of towers within radius_km (single linkage, great circle)."""
    s = sites_df.drop_duplicates("site_id").set_index("site_id").loc[list(site_ids)]
    lat, lon = s["tower_lat"].to_numpy(float), s["tower_lon"].to_numpy(float)
    n = len(s)
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    D = _haversine_km(lat[:, None], lon[:, None], lat[None, :], lon[None, :])
    for i in range(n):
        for j in range(i + 1, n):
            if D[i, j] <= radius_km:
                ri, rj = find(i), find(j)
                if ri != rj:
                    parent[max(ri, rj)] = min(ri, rj)
    roots = [find(i) for i in range(n)]
    ids = {r: c for c, r in enumerate(dict.fromkeys(roots))}
    return {sid: ids[r] for sid, r in zip(s.index, roots)}


def _prep(per_site_df, cluster_map):
    d = per_site_df.sort_values("site_id").reset_index(drop=True)
    labels = d["site_id"].map(cluster_map)
    if labels.isna().any():
        raise KeyError(f"sites without a cluster: {d.loc[labels.isna(), 'site_id'].tolist()}")
    codes, _ = pd.factorize(labels)
    return d, codes


def _pct(vals):
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(lo), float(hi)


def _boot_mean(values, codes, n_boot, seed):
    nc = int(codes.max()) + 1
    csum = np.bincount(codes, weights=values, minlength=nc)
    ccnt = np.bincount(codes, minlength=nc).astype(float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, nc, (n_boot, nc))
    return float(values.mean()), *_pct(csum[idx].sum(axis=1) / ccnt[idx].sum(axis=1))


def cluster_bootstrap(per_site_df, value_col, cluster_map, n_boot=4000, seed=0):
    """Resample clusters with replacement (as many draws as clusters); estimate = mean of the per-site values of all
    sites in the drawn clusters. Returns (estimate, 2.5%, 97.5%). Singleton clusters == metrics.site_bootstrap."""
    d, codes = _prep(per_site_df, cluster_map)
    return _boot_mean(d[value_col].to_numpy(float), codes, n_boot, seed)


def cluster_bootstrap_paired(per_site_a, per_site_b, column, cluster_map, n_boot=4000, seed=0):
    """Paired version: bootstrap of mean(b[column]) - mean(a[column]) over the same drawn clusters."""
    a = per_site_a.sort_values("site_id").reset_index(drop=True)
    b = per_site_b.sort_values("site_id").reset_index(drop=True)
    assert a["site_id"].tolist() == b["site_id"].tolist(), "site sets differ"
    _, codes = _prep(a, cluster_map)
    return _boot_mean(b[column].to_numpy(float) - a[column].to_numpy(float), codes, n_boot, seed)


def cluster_bootstrap_stat(per_site_df, stat_fn, cluster_map, n_boot=4000, seed=0):
    """Same resampling for a statistic of the per-site frame (p10, share below, nanmean of rel_width, ...)."""
    d, codes = _prep(per_site_df, cluster_map)
    nc = int(codes.max()) + 1
    members = [np.nonzero(codes == c)[0] for c in range(nc)]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, nc, (n_boot, nc))
    vals = np.empty(n_boot)
    for b in range(n_boot):
        vals[b] = stat_fn(d.iloc[np.concatenate([members[c] for c in idx[b]])])
    return float(stat_fn(d)), *_pct(vals)
