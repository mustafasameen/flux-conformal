"""Stage 05c logic: the CarbonBench independent-tower test. Pure functions, no I/O.

rule_and_control builds the registered rule (HCP, CQR on the QRF, Gaussian kernel in the vector space) and its width-matched
uniform control with the existing functions of locality.py / controls.py, exactly as stage 03e builds A8qc and A8qc_wm, and returns
the per-tower contrast  deficit(cov_rule) - deficit(cov_wm)  (floored scoring; negative = gain).
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from . import conformal as cf
from . import controls as ct
from . import locality as lc
from .controls import _raw
from .property import deficit_per_tower, spearman

ALPHA = 0.10
HALF_GAIN = -0.0008          # half the exploratory 03f gain (registered reporting rule)
FALLBACK_SHARE = 0.05
WM_TOL = 1e-9
N_BOOT = 4000
SENTENCES = {
    "RESTS_ON_ONE": "a gain is present but rests on one tower or one cluster",
    "WORSE": "worse than uniform widening",
    "HALF_EXCLUDED": "a gain of half the exploratory size or more is excluded",
    "INCONCLUSIVE": "inconclusive at this power",
}


# ------------------------------------------------------------------ rule and control
def rule_and_control(calib, test, sites, V, k, alpha=ALPHA):
    """calib: fold-fit rows (site_id, date, y, qrf_q05, qrf_q95, ...). test: full-fit rows incl. y (y is set aside before the rule;
    the frames handed to the interval builders carry no response). V: z-scored vectors indexed by site_id (None = geographic
    kernel, the S2 comparator). Returns (per-tower table, info, iv). iv is per day: site_id, date, y, qrf_q05, qrf_q95, and
    lo/hi/empty for 'rule' and 'wm' (floored)."""
    assert "y" in test.columns, "test must carry y (it is detached before the rule and re-attached for scoring)"
    y = test["y"].to_numpy(float)
    test_noy = test.drop(columns=["y"]).reset_index(drop=True)
    lc.assert_no_response(test_noy, what="test frame handed to the rule")
    if V is None:
        lo, hi, ri = ct.geo_weighted_intervals(calib, test_noy, sites, alpha, k, "cqr_qrf", mode="hcp")
        q_by, fb, fb_towers, miss = ri["q_by_tower"], ri["n_fallback"], ri["fallback_towers"], []
    else:
        lo, hi, ri = lc.weighted_with_vectors(calib, test_noy, sites, V, alpha, k, "cqr_qrf")
        q_by, fb, fb_towers, miss = ri.get("q_by_tower", {}), ri["n_fallback"], ri["fallback_towers"], ri["missing_vector_towers"]
    iv = test_noy[["site_id", "date"]].copy()
    lc.add_arm(iv, "rule", lo, hi)
    target = lc.mean_floored_width(iv, "rule")
    lo_w, hi_w, c, bad = lc.width_matched_floored(test_noy, target)
    lc.add_arm(iv, "wm", lo_w, hi_w, bad)
    err = abs(lc.mean_floored_width(iv, "wm") - target)
    iv.insert(2, "y", y)
    iv["qrf_q05"] = test_noy["qrf_q05"].to_numpy(float)
    iv["qrf_q95"] = test_noy["qrf_q95"].to_numpy(float)
    pr = lc.per_site_arm_floored(iv, "rule", alpha)
    pw = lc.per_site_arm_floored(iv, "wm", alpha)
    assert pr["site_id"].tolist() == pw["site_id"].tolist()
    t = pd.DataFrame({"site_id": pr["site_id"].to_numpy(), "n_days": pr["n_days"].to_numpy(), "cov_rule": pr["coverage"].to_numpy(),
                      "cov_wm": pw["coverage"].to_numpy(), "width_rule": pr["mean_width"].to_numpy(),
                      "width_wm": pw["mean_width"].to_numpy()})
    t["q_rule"] = t["site_id"].map(q_by).astype(float)
    t["contrast"] = deficit_per_tower(t["cov_rule"]) - deficit_per_tower(t["cov_wm"])
    info = {"k": int(k), "c": float(c), "target_width": float(target), "width_match_abs_err": float(err), "n_fallback": int(fb),
            "fallback_towers": list(fb_towers), "missing_vector_towers": list(miss), "n_towers": int(len(t)),
            "n_collapsed_wm_rows": int(bad.sum()), "mean_contrast": float(t["contrast"].mean())}
    return t, info, iv


def rematch(iv, keep_towers, alpha=ALPHA):
    """Drop every tower outside keep_towers and recompute c on the remaining towers (width_matched_floored on their predictions,
    target = the rule's floored site-weighted mean width over them). Rule intervals are unchanged: a test tower never enters
    another's threshold. Returns {mean_contrast, c, n_towers, abs_err}."""
    keep = set(keep_towers)
    sub = iv[iv["site_id"].isin(keep)].reset_index(drop=True)
    if sub.empty:
        raise ValueError("no towers left after the drop")
    target = lc.mean_floored_width(sub, "rule")
    lo, hi, c, bad = lc.width_matched_floored(sub[["site_id", "date", "qrf_q05", "qrf_q95"]], target)
    tmp = sub[["site_id", "y", "lo_rule", "hi_rule", "empty_rule"]].copy()
    lc.add_arm(tmp, "wm2", lo, hi, bad)
    err = abs(lc.mean_floored_width(tmp, "wm2") - target)
    pr = lc.per_site_arm_floored(tmp, "rule", alpha)
    pw = lc.per_site_arm_floored(tmp, "wm2", alpha)
    con = deficit_per_tower(pr["coverage"]) - deficit_per_tower(pw["coverage"])
    return {"mean_contrast": float(np.mean(con)), "c": float(c), "n_towers": int(len(pr)), "abs_err": float(err)}


def drop_one(per_tower, iv, alpha=ALPHA):
    """(b): remove the tower with the most negative per-tower contrast (first in site order on a tie), rematch c."""
    i = int(np.argmin(per_tower["contrast"].to_numpy(float)))
    name = str(per_tower["site_id"].iloc[i])
    r = rematch(iv, [s for s in per_tower["site_id"] if s != name], alpha)
    return {"tower": name, "tower_contrast": float(per_tower["contrast"].iloc[i]), **r}


def drop_cluster(per_tower, iv, cmap, alpha=ALPHA):
    """(c): remove the 50-km cluster with the most negative sum of per-tower contrasts, rematch c."""
    cl = per_tower["site_id"].map(cmap)
    sums = per_tower["contrast"].groupby(cl.to_numpy()).sum().sort_index()
    cid = sums.idxmin()
    gone = per_tower.loc[(cl == cid).to_numpy(), "site_id"].tolist()
    r = rematch(iv, [s for s in per_tower["site_id"] if s not in set(gone)], alpha)
    return {"cluster": int(cid) if isinstance(cid, (int, np.integer)) else cid, "cluster_towers": gone,
            "cluster_sum_contrast": float(sums.min()), **r}


# ------------------------------------------------------------------ studentized cluster bootstrap
def cluster_codes(site_ids, cmap):
    """Integer cluster code per site (site order given), from a site -> cluster map."""
    lab = pd.Series(list(site_ids)).map(cmap)
    if lab.isna().any():
        raise KeyError(f"sites without a cluster: {pd.Series(list(site_ids))[lab.isna()].tolist()[:5]}")
    return pd.factorize(lab)[0]


def studentized(v, codes, n_boot=N_BOOT, seed=0):
    """Studentized 50-km cluster bootstrap, arithmetic of carbonbench._t_upper. m = sum_c S_c / sum_c n_c;
    SE = sqrt(C/(C-1) sum_c (S_c - m n_c)^2) / sum_c n_c; idx = default_rng(seed).integers(0, C, (n_boot, C)); t* = (m* - m)/SE*;
    U = m - t*(5th pct) SE; L = m - t*(95th pct) SE (two-sided 90% interval [L, U]). Returns a dict."""
    v = np.asarray(v, float)
    codes = np.asarray(codes)
    nc = int(codes.max()) + 1
    if nc < 2:
        return {"m": float(v.mean()), "se": float("nan"), "L": float("-inf"), "U": float("inf"), "n_clusters": nc, "n_boot": n_boot}
    cs = np.bincount(codes, weights=v, minlength=nc)
    cc = np.bincount(codes, minlength=nc).astype(float)

    def est_se(S, N):
        m = S.sum(-1) / N.sum(-1)
        r = S - m[..., None] * N
        return m, np.sqrt((r ** 2).sum(-1) * nc / (nc - 1)) / N.sum(-1)

    m0, se0 = est_se(cs, cc)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, nc, (n_boot, nc))
    mb, seb = est_se(cs[idx], cc[idx])
    t = (mb - m0) / np.where(seb > 0, seb, np.inf)
    p5, p95 = (float(x) for x in np.percentile(t, [5, 95]))
    return {"m": float(m0), "se": float(se0), "L": float(m0 - p95 * se0), "U": float(m0 - p5 * se0), "t_p5": p5, "t_p95": p95,
            "n_clusters": nc, "n_boot": int(n_boot)}


# ------------------------------------------------------------------ secondaries
def tower_bootstrap(v, n_boot=N_BOOT, seed=0, level=90.0):
    """S3: tower-level percentile interval of the mean (default_rng(seed).integers(0, n, (n_boot, n)))."""
    v = np.asarray(v, float)
    idx = np.random.default_rng(seed).integers(0, len(v), (n_boot, len(v)))
    lo, hi = np.percentile(v[idx].mean(axis=1), [(100 - level) / 2, 100 - (100 - level) / 2])
    return float(lo), float(hi)


def sign_flip_p(v, n_flip=10000, seed=0):
    """S3: one-sided sign-flip p = (1 + #{mean* <= observed}) / (1 + n_flip), random sign vectors from default_rng(seed)."""
    v = np.asarray(v, float)
    rng = np.random.default_rng(seed)
    signs = rng.integers(0, 2, size=(n_flip, len(v))) * 2.0 - 1.0
    means = (signs * v).mean(axis=1)
    return float((1 + np.sum(means <= v.mean())) / (1 + n_flip))


def permute_vectors(V, cal_sites, perm):
    """Calibration rows of V permuted among the calibration towers (V.loc[cal[i]] <- V.loc[cal[perm[i]]]); test rows fixed."""
    cal = list(cal_sites)
    Vp = V.copy()
    Vp.loc[cal] = V.loc[cal].to_numpy()[np.asarray(perm)]
    return Vp


def _perm_chunk(calib, test, sites, V, cal_sites, perms, k, alpha):
    return [float(rule_and_control(calib, test, sites, permute_vectors(V, cal_sites, p), k, alpha)[1]["mean_contrast"]) for p in perms]


def perm_null(calib, test, sites, V, cal_sites, k, n_perm, observed, seed=0, alpha=ALPHA, n_jobs=1):
    """S1: n_perm draws, rng = default_rng(seed), each draw permutes the calibration rows of V among the calibration towers; the
    test rows stay. p = (1 + #{perm contrast <= observed}) / (1 + n_perm). Returns (contrasts array, p)."""
    rng = np.random.default_rng(seed)
    perms = [rng.permutation(len(cal_sites)) for _ in range(n_perm)]
    chunks = [perms[i::max(n_jobs, 1)] for i in range(max(n_jobs, 1))]
    if n_jobs > 1:
        try:
            from joblib import Parallel, delayed
            outs = Parallel(n_jobs=n_jobs)(delayed(_perm_chunk)(calib, test, sites, V, cal_sites, c, k, alpha) for c in chunks)
        except ImportError:
            outs = [_perm_chunk(calib, test, sites, V, cal_sites, c, k, alpha) for c in chunks]
    else:
        outs = [_perm_chunk(calib, test, sites, V, cal_sites, c, k, alpha) for c in chunks]
    con = np.empty(n_perm)
    for i, o in enumerate(outs):                      # chunk i holds draws i, i + n_jobs, ...
        con[i::max(n_jobs, 1)] = o
    p = float((1 + np.sum(con <= observed)) / (1 + n_perm))
    return con, p


def vector_distances(V, from_sites, to_sites):
    A = V.loc[list(from_sites)].to_numpy(float)
    B = V.loc[list(to_sites)].to_numpy(float)
    return np.sqrt(((A[:, None, :] - B[None, :, :]) ** 2).sum(-1))


def kish_ess_by_tower(V, cal_sites, test_sites, k):
    """S4: per test tower, (sum beta)^2 / sum beta^2 for the Gaussian weights of geo_weighted_intervals' vector mode (Euclidean
    distance in V, bandwidth = distance to the k-th nearest calibration tower). Returns (ess, sum_beta) in test_sites order."""
    D = vector_distances(V, test_sites, cal_sites)
    ess, sb = np.empty(len(D)), np.empty(len(D))
    for i, d in enumerate(D):
        b = float(np.sort(d)[min(k, len(d)) - 1])
        beta = np.exp(-(d ** 2) / (2.0 * b ** 2)) if b > 0 else (d == 0).astype(float)
        sb[i] = beta.sum()
        s2 = float((beta ** 2).sum())
        ess[i] = sb[i] ** 2 / s2 if s2 > 0 else 0.0
    return ess, sb


def own_score_quantile(iv, level=1 - ALPHA):
    """S5 reference: each test tower's own 90% quantile of its CQR scores (np.quantile, as property.CalTowers.q_own).
    Uses the tower's own y: scoring only. Returns a Series indexed by site_id (sorted)."""
    lo, hi = _raw("qrf_q05", "qrf_q95", iv)
    s = pd.Series(cf.cqr_scores(iv["y"].to_numpy(float), lo, hi))
    return s.groupby(iv["site_id"].to_numpy(), sort=True).apply(lambda x: float(np.quantile(x.to_numpy(), level)))


def spearman_threshold(q_rule, q_own):
    return float(spearman(np.asarray(q_rule, float), np.asarray(q_own, float)))


def g0_control(calib, test, alpha=ALPHA):
    """S6: G0 = the site-equal unweighted HCP threshold for every test tower. Returns (per-tower table, q)."""
    assert "y" in test.columns
    y = test["y"].to_numpy(float)
    tn = test.drop(columns=["y"]).reset_index(drop=True)
    sc = cf.cqr_scores(calib["y"], *_raw("qrf_q05", "qrf_q95", calib))
    q = cf.calibrate(sc, calib["site_id"].to_numpy(), alpha, "site_equal")
    tlo, thi = _raw("qrf_q05", "qrf_q95", tn)
    iv = tn[["site_id", "date"]].copy()
    lc.add_arm(iv, "g0", *cf.cqr_interval(tlo, thi, q))
    iv["y"] = y
    p = lc.per_site_arm_floored(iv, "g0", alpha)
    return p, float(q)


def median_width_control(iv, alpha=ALPHA):
    """S7: constant c such that the MEDIAN over test towers of the tower's mean floored width equals the rule's median.
    Returns (table with site_id, coverage, mean_width, c, abs_err)."""
    sid = iv["site_id"].to_numpy()
    _, codes = np.unique(sid, return_inverse=True)
    n = int(codes.max()) + 1
    cnt = np.bincount(codes, minlength=n)
    blo, bhi = _raw("qrf_q05", "qrf_q95", iv)
    w0 = bhi - blo
    wr = (iv["hi_rule"] - iv["lo_rule"]).to_numpy(float)
    target = float(np.median(np.bincount(codes, weights=wr, minlength=n) / cnt))

    def f(c):
        return float(np.median(np.bincount(codes, weights=np.maximum(w0 + 2.0 * c, 0.0), minlength=n) / cnt))

    lo = -0.5 * float(w0.max()) - 1.0
    hi = max(1.0, target)
    while f(hi) < target:
        hi *= 2.0
    for _ in range(300):
        mid = 0.5 * (lo + hi)
        if mid == lo or mid == hi:
            break
        if f(mid) < target:
            lo = mid
        else:
            hi = mid
    c = 0.5 * (lo + hi)
    tmp = iv[["site_id", "y"]].copy()
    lo_i, hi_i, bad = lc.normalise_floored(blo - c, bhi + c)
    lc.add_arm(tmp, "med", lo_i, hi_i, bad)
    p = lc.per_site_arm_floored(tmp, "med", alpha)
    wm = np.bincount(codes, weights=np.maximum(w0 + 2.0 * c, 0.0), minlength=n) / cnt
    return p, {"c": float(c), "target_median_width": target, "achieved_median_width": float(np.median(wm)),
               "abs_err": abs(float(np.median(wm)) - target)}


def covariate_shift(V, cal_sites, test_sites, level=95.0):
    """S11: nearest calibration tower (Euclidean in V) of each test tower, the `level` percentile of the calibration towers'
    leave-one-out nearest-neighbour distances, and the flag nn > that percentile. Returns (nn, threshold, flag)."""
    Dc = vector_distances(V, cal_sites, cal_sites)
    np.fill_diagonal(Dc, np.inf)
    thr = float(np.percentile(Dc.min(axis=1), level))
    nn = vector_distances(V, test_sites, cal_sites).min(axis=1)
    return nn, thr, nn > thr


def rmse(a, b):
    return float(np.sqrt(np.mean((np.asarray(a, float) - np.asarray(b, float)) ** 2)))


# ------------------------------------------------------------------ validity and reporting
def validity(info, n_test, red_line, vectors, clusters_equal, fallback_share=FALLBACK_SHARE):
    """The registered validity conditions. info: rule_and_control's info; red_line: {'rmse_qrf','rmse_clim'};
    vectors: {'n_missing', 'n_zero_filled'}; clusters_equal: bool. A run failing any is not read."""
    lim = int(math.ceil(fallback_share * n_test))        # 5% of 210 -> 11 (registered: "<= 5% of test towers (11)")
    checks = {
        "width_match_error": {"pass": bool(info["width_match_abs_err"] < WM_TOL), "value": info["width_match_abs_err"], "limit": WM_TOL},
        "threshold_fallbacks": {"pass": bool(info["n_fallback"] <= lim), "value": int(info["n_fallback"]), "limit": lim},
        "vectors_missing_or_zero_filled": {"pass": bool(vectors["n_missing"] == 0 and vectors["n_zero_filled"] == 0),
                                           "value": dict(vectors), "limit": 0},
        "qrf_beats_climatology": {"pass": bool(red_line["rmse_qrf"] < red_line["rmse_clim"]), "value": dict(red_line),
                                  "limit": "rmse_qrf < rmse_clim"},
        "clusters_equal_audit": {"pass": bool(clusters_equal), "value": bool(clusters_equal), "limit": True},
    }
    return {"all_pass": all(c["pass"] for c in checks.values()), "checks": checks}


def reporting(summary):
    """The registered reporting rule. summary needs: validity{all_pass, checks}, primary{m, L, U, b{contrast, tower},
    c{contrast, cluster}}. Validity gate first (NOT_READ). PASS = U < 0 and (b) < 0 and (c) < 0. On FAIL: U < 0 but (b) or (c) fails
    -> RESTS_ON_ONE (named); else L > 0 -> WORSE; else L > -0.0008 -> HALF_EXCLUDED; else INCONCLUSIVE. Never 'no effect'."""
    v = summary["validity"]
    if not v["all_pass"]:
        failed = sorted(k for k, c in v["checks"].items() if not c["pass"])
        return {"verdict": "NOT_READ", "sentence": "not read: validity condition(s) failed: " + ", ".join(failed),
                "conditions": {"a": None, "b": None, "c": None}}
    p = summary["primary"]
    a, b, c = bool(p["U"] < 0), bool(p["b"]["contrast"] < 0), bool(p["c"]["contrast"] < 0)
    cond = {"a": a, "b": b, "c": c}
    if a and b and c:
        s = (f"PASS: the climate-driver weighting beats width-matched uniform widening on independent towers "
             f"(contrast {p['m']:+.6f}, 90% interval [{p['L']:+.6f}, {p['U']:+.6f}]; without tower {p['b']['tower']} "
             f"{p['b']['contrast']:+.6f}; without cluster {p['c']['cluster']} {p['c']['contrast']:+.6f})")
        return {"verdict": "PASS", "sentence": s, "conditions": cond}
    if a and not (b and c):
        named = []
        if not b:
            named.append(f"tower {p['b']['tower']} (contrast without it {p['b']['contrast']:+.6f})")
        if not c:
            named.append(f"cluster {p['c']['cluster']} (contrast without it {p['c']['contrast']:+.6f})")
        return {"verdict": "RESTS_ON_ONE", "sentence": SENTENCES["RESTS_ON_ONE"] + ": " + "; ".join(named), "conditions": cond}
    if p["L"] > 0:
        return {"verdict": "WORSE", "sentence": SENTENCES["WORSE"], "conditions": cond}
    if p["L"] > HALF_GAIN:
        return {"verdict": "HALF_EXCLUDED", "sentence": SENTENCES["HALF_EXCLUDED"], "conditions": cond}
    return {"verdict": "INCONCLUSIVE", "sentence": SENTENCES["INCONCLUSIVE"], "conditions": cond}


# ------------------------------------------------------------------ known answers
def make_synthetic(n_cal, n_test, n_days_pool, seed=0, corr=1.0, hetero=0.7, base_sd=0.8, max_days=300, min_days=30):
    """Synthetic towers for K1b/K1c/K2/K3. Each tower has a latent u ~ N(0,1) that sets its score scale, sd = base_sd exp(hetero u);
    the 1-D covariate (the vector V) is x = corr u + sqrt(1 - corr^2) z, so corr = 1 plants the effect (scale is a smooth function of
    the covariate) and corr = 0 is the null (the same tower-to-tower heterogeneity, covariate independent of it). Predictions are
    fixed (q05 = -1, q50 = 0, q95 = +1), y ~ N(0, sd^2), so the CQR score is |y| - 1. n_days per tower is sampled from n_days_pool
    (capped at max_days, floor min_days). Test towers sit in groups of 1-4 towers ~0.1 degree apart (multi-tower 50-km clusters);
    calibration towers are scattered. Returns (calib, test incl. y, sites, V)."""
    rng = np.random.default_rng(seed)
    pool = np.asarray(n_days_pool, int)

    def days(n):
        return np.clip(rng.choice(pool, n), min_days, max_days)

    cal_ids = [f"C{i:03d}" for i in range(n_cal)]
    tst_ids = [f"T{i:03d}" for i in range(n_test)]
    ids = cal_ids + tst_ids
    u = rng.normal(0, 1, n_cal + n_test)
    x = corr * u + np.sqrt(max(1.0 - corr ** 2, 0.0)) * rng.normal(0, 1, n_cal + n_test)
    nd = np.concatenate([days(n_cal), days(n_test)])
    rows = []
    for s, ui, n in zip(ids, u, nd):
        sd = base_sd * np.exp(hetero * ui)
        rows.append(pd.DataFrame({"site_id": s, "date": pd.date_range("2001-01-01", periods=int(n)), "y": rng.normal(0, sd, int(n)),
                                  "qrf_q05": -1.0, "qrf_q50": 0.0, "qrf_q95": 1.0}))
    allr = pd.concat(rows, ignore_index=True)
    calib = allr[allr["site_id"].isin(cal_ids)].reset_index(drop=True)
    test = allr[allr["site_id"].isin(tst_ids)].reset_index(drop=True)
    lat, lon = list(rng.uniform(-60, 60, n_cal)), list(rng.uniform(-180, 180, n_cal))
    i = 0
    while i < n_test:
        g = int(rng.integers(1, 5))
        la, lo = rng.uniform(-60, 60), rng.uniform(-180, 180)
        for j in range(min(g, n_test - i)):
            lat.append(la + 0.1 * j)
            lon.append(lo)
        i += g
    sites = pd.DataFrame({"site_id": ids, "tower_lat": lat, "tower_lon": lon})
    V = pd.DataFrame({"x0": x}, index=pd.Index(ids, name="site_id"))
    return calib, test, sites, V


def _cluster_map(sites, test_ids):
    return ct.geo_clusters(sites, list(test_ids), 50.0)


def known_answer_k2(n_days_pool, n_cal, n_test, k, seed=0, corr=1.0, max_days=300, n_boot=N_BOOT):
    """K2 planted: scale is a smooth function of the covariate used as V; the studentized upper bound must be < 0."""
    calib, test, sites, V = make_synthetic(n_cal, n_test, n_days_pool, seed, corr, max_days=max_days)
    t, info, _ = rule_and_control(calib, test, sites, V, k)
    cm = _cluster_map(sites, sorted(test["site_id"].unique()))
    st = studentized(t["contrast"], cluster_codes(t["site_id"], cm), n_boot, 0)
    return {"pass": bool(st["U"] < 0), "m": st["m"], "L": st["L"], "U": st["U"], "n_clusters": st["n_clusters"], "n_towers": len(t),
            "corr": corr, "width_match_abs_err": info["width_match_abs_err"]}


def known_answer_k3(n_days_pool, n_cal, n_test, k, n_rep=200, seed=1000, max_days=300, n_boot=N_BOOT, max_rate=0.05):
    """K3 rule null: covariate independent of the scores (corr 0), n_rep replicates; the rejection rate of U < 0 must be <= max_rate.
    The mean contrast is reported (random weights give a positive mean,). Gated only at n_rep >= 200."""
    rej, ms = 0, []
    for r in range(n_rep):
        calib, test, sites, V = make_synthetic(n_cal, n_test, n_days_pool, seed + r, 0.0, max_days=max_days)
        t, _, _ = rule_and_control(calib, test, sites, V, k)
        cm = _cluster_map(sites, sorted(test["site_id"].unique()))
        st = studentized(t["contrast"], cluster_codes(t["site_id"], cm), n_boot, 0)
        rej += st["U"] < 0
        ms.append(st["m"])
    rate = rej / n_rep
    gated = n_rep >= 200
    return {"pass": bool(rate <= max_rate) if gated else True, "gated": gated, "rejection_rate": float(rate), "n_rep": n_rep,
            "mean_contrast": float(np.mean(ms)), "max_rate": max_rate}


def known_answer_k1b(calib, test, sites, V, k, tower=None, alpha=ALPHA):
    """K1b invariance. (i) Perturbing one test tower's predictions leaves every OTHER test tower's q_rule unchanged (exactly).
    (ii) Perturbing the test responses leaves c and every q_rule unchanged (exactly). (iii) c is a function of the test predictions:
    for a fixed target width, width_matched_floored returns a different c on the perturbed predictions. (Inside rule_and_control the
    target moves with the rule's own widths, so c equals the mean threshold unless a floor binds; (iii) is therefore checked at a
    fixed target.)"""
    t0, i0, _ = rule_and_control(calib, test, sites, V, k, alpha)
    j = tower if tower is not None else str(t0["site_id"].iloc[0])
    tp = test.copy()
    m = tp["site_id"] == j
    tp.loc[m, "qrf_q05"] = tp.loc[m, "qrf_q05"] - 3.0
    tp.loc[m, "qrf_q95"] = tp.loc[m, "qrf_q95"] + 5.0
    t1, i1, _ = rule_and_control(calib, tp, sites, V, k, alpha)
    a = t0.set_index("site_id")["q_rule"]
    b = t1.set_index("site_id")["q_rule"]
    others = [s for s in a.index if s != j]
    q_same = bool(np.array_equal(a.loc[others].to_numpy(), b.loc[others].to_numpy()))
    ty = test.copy()
    rng = np.random.default_rng(0)
    ty["y"] = ty["y"].to_numpy(float) + rng.normal(0, 5.0, len(ty))
    t2, i2, _ = rule_and_control(calib, ty, sites, V, k, alpha)
    c_same_y = bool(i2["c"] == i0["c"])
    q_same_y = bool(np.array_equal(t0["q_rule"].to_numpy(), t2["q_rule"].to_numpy()))
    tn, tpn = test.drop(columns=["y"]), tp.drop(columns=["y"])
    c_fix_a = lc.width_matched_floored(tn, i0["target_width"])[2]
    c_fix_b = lc.width_matched_floored(tpn, i0["target_width"])[2]
    c_depends = bool(c_fix_a != c_fix_b)
    return {"pass": bool(q_same and c_same_y and q_same_y and c_depends), "perturbed_tower": j,
            "other_towers_q_unchanged": q_same, "c_unchanged_by_y": c_same_y, "q_unchanged_by_y": q_same_y,
            "c_depends_on_test_predictions_at_fixed_target": c_depends, "c_base": i0["c"], "c_perturbed_predictions": i1["c"],
            "c_perturbed_y": i2["c"], "c_fixed_target_base": c_fix_a, "c_fixed_target_perturbed": c_fix_b}


def known_answer_k1c(calib, test, sites, V, k, cmap, alpha=ALPHA, tol=1e-9):
    """K1c: drop-one (b) and drop-cluster (c) equal a brute-force rerun of rule_and_control without the tower / cluster, to 1e-9."""
    t, _, iv = rule_and_control(calib, test, sites, V, k, alpha)
    b = drop_one(t, iv, alpha)
    c = drop_cluster(t, iv, cmap, alpha)
    out = {}
    for name, d, gone in (("b", b, [b["tower"]]), ("c", c, c["cluster_towers"])):
        bf = rule_and_control(calib, test[~test["site_id"].isin(gone)], sites, V, k, alpha)[1]["mean_contrast"]
        out[name] = {"rematch": d["mean_contrast"], "brute_force": float(bf), "abs_diff": abs(d["mean_contrast"] - bf),
                     "removed": gone, "pass": bool(abs(d["mean_contrast"] - bf) <= tol)}
    out["pass"] = bool(out["b"]["pass"] and out["c"]["pass"])
    return out
