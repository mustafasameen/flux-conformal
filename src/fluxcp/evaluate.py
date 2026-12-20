"""Stage 03 logic: interval arms A0-A6, A9, evaluation tables, and the registered-prediction scoring. Uses conformal.py and metrics.py only; imports neither lightgbm nor quantile_forest."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import conformal as cf
from . import metrics as mt

ARMS = ["A0", "A1", "A2", "A3", "A4", "A5", "A6", "A9"]
CONTRAST_PAIRS = [("A1", "A9"), ("A2", "A5"), ("A3", "A4"), ("A4", "A5"), ("A4", "A9"), ("A4", "A6")] + \
                 [("A0", x) for x in ["A1", "A2", "A3", "A4", "A5", "A6", "A9"]]
CONTRAST_COLS = ["coverage", "mean_width", "interval_score"]
# US-ONA is Onaqui, Utah (40.18N, 112.45W), not Florida. The two Florida towers in the data:
FLORIDA = ["US-SP1", "US-xDS"]
# US Southeast towers in TA40's test set (lat 24.3-36.6, lon -91.7 to -75.0); descriptive only, defined after the TA40 read.
SOUTHEAST = ["US-Akn", "US-HB1", "US-HB2", "US-HB3", "US-NC4", "US-RGA", "US-SP1", "US-xDL", "US-xDS", "US-xJE", "US-xTA"]
CELLS = [("spatial", "GPP"), ("spatial", "ET"), ("TA40", "GPP"), ("TA40", "ET")]
TOL = 1e-12


def _fin(v):
    """JSON-safe float (inf -> string)."""
    v = float(v)
    return v if np.isfinite(v) else ("inf" if v > 0 else ("-inf" if v < 0 else "nan"))


# ------------------------------------------------------------------ arms
def a0_intervals(calib, test, lo_q=0.05, hi_q=0.95, min_cell=30):
    """Climatology: quantiles of calib y by (igbp, month); < min_cell rows -> igbp only; unseen igbp -> global."""
    cell, ig = {}, {}
    for key, g in calib.groupby(["igbp", "month"]):
        cell[key] = (len(g), np.quantile(g["y"], [lo_q, hi_q]))
    for key, g in calib.groupby("igbp"):
        ig[key] = np.quantile(g["y"], [lo_q, hi_q])
    glob = np.quantile(calib["y"], [lo_q, hi_q])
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


def build_arms(calib, test, alpha=0.10, min_sites=9, min_cell=30):
    # min_sites=9 is the smallest site count for which the site-equal 90% quantile is finite
    # (needs ceil((1-alpha)(K+1)) <= K, i.e. K >= 9 at alpha=0.10); smaller IGBP classes use the global A4 quantile.
    """calib/test need site_id, date (or month), y, igbp and PRED_COLS. Returns (intervals df, info dict)."""
    calib, test = calib.copy(), test.copy()
    for d in (calib, test):
        if "month" not in d:
            d["month"] = pd.to_datetime(d["date"]).dt.month
    grp = calib["site_id"].to_numpy()
    out = test[["site_id", "date", "y", "igbp"]].reset_index(drop=True).copy()
    info = {"q": {}}

    lo, hi, fb = a0_intervals(calib, test, min_cell=min_cell)
    out["lo_A0"], out["hi_A0"] = lo, hi
    info["a0_fallbacks"] = fb

    def raw(a, b, d):
        x, y_ = d[a].to_numpy(float), d[b].to_numpy(float)
        return np.minimum(x, y_), np.maximum(x, y_)

    out["lo_A1"], out["hi_A1"] = raw("qrf_q05", "qrf_q95", test)
    out["lo_A2"], out["hi_A2"] = raw("lgb_q05", "lgb_q95", test)
    info["crossing_rate"] = {
        "lgb_calib": float((calib["lgb_q05"] > calib["lgb_q95"]).mean()),
        "lgb_test": float((test["lgb_q05"] > test["lgb_q95"]).mean()),
        "qrf_calib": float((calib["qrf_q05"] > calib["qrf_q95"]).mean()),
        "qrf_test": float((test["qrf_q05"] > test["qrf_q95"]).mean())}

    res_c = cf.residual_scores(calib["y"], calib["xgb_mean"])
    for arm, method in (("A3", "pooled"), ("A4", "site_equal")):
        q = cf.calibrate(res_c, grp, alpha, method)
        info["q"][arm] = q
        out[f"lo_{arm}"], out[f"hi_{arm}"] = cf.residual_interval(test["xgb_mean"].to_numpy(float), q)

    for arm, (a, b) in (("A5", ("lgb_q05", "lgb_q95")), ("A9", ("qrf_q05", "qrf_q95"))):
        clo, chi = raw(a, b, calib)
        q = cf.calibrate(cf.cqr_scores(calib["y"], clo, chi), grp, alpha, "site_equal")
        info["q"][arm] = q
        tlo, thi = raw(a, b, test)
        out[f"lo_{arm}"], out[f"hi_{arm}"] = cf.cqr_interval(tlo, thi, q)

    qs, fbk = cf.mondrian_calibrate(res_c, grp, calib["igbp"].to_numpy(), alpha, "site_equal", min_sites=min_sites)
    q_glob = info["q"]["A4"]
    qrow = np.array([qs.get(g, q_glob) for g in test["igbp"].to_numpy()], dtype=float)
    yh = test["xgb_mean"].to_numpy(float)
    out["lo_A6"], out["hi_A6"] = yh - qrow, yh + qrow
    info["q"]["A6_global"] = q_glob
    info["a6_per_igbp_q"] = {str(k): v for k, v in qs.items()}
    info["a6_fallback"] = {str(k): bool(v) for k, v in fbk.items()}
    info["a6_unseen_igbp_test_rows"] = int((~test["igbp"].isin(list(qs))).sum())
    return out, info


# ------------------------------------------------------------------ tables
def per_site_all(intervals, alpha=0.10):
    parts = []
    for arm in ARMS:
        lo, hi = f"lo_{arm}", f"hi_{arm}"
        t = mt.per_site_table(intervals, "site_id", "y", lo, hi)
        sc = {sid: mt.interval_score(g["y"], g[lo], g[hi], alpha) for sid, g in intervals.groupby("site_id", sort=True)}
        t["interval_score"] = t["site_id"].map(sc)
        t.insert(0, "arm", arm)
        parts.append(t)
    return pd.concat(parts, ignore_index=True)


_STATS = {
    "site_weighted_coverage": lambda p: p["coverage"].mean(),
    "p10_site_coverage": lambda p: np.percentile(p["coverage"].to_numpy(float), 10),
    "share_sites_below": lambda p: np.mean(p["coverage"].to_numpy(float) < 0.80),
    "mean_width": lambda p: p["mean_width"].mean(),
    "mean_rel_width": lambda p: np.nanmean(p["rel_width"].to_numpy(float)),
    "interval_score": lambda p: p["interval_score"].mean(),
}


def summary_table(intervals, per_site, n_boot=4000, seed=0):
    rows = []
    for arm in ARMS:
        ps = per_site[per_site["arm"] == arm].reset_index(drop=True)
        for metric, fn in _STATS.items():
            est, lo, hi = mt.site_bootstrap(ps, fn, n_boot=n_boot, seed=seed)
            rows.append((arm, metric, est, lo, hi))
        covered = pd.DataFrame({"covered": ((intervals["y"] >= intervals[f"lo_{arm}"]) &
                                            (intervals["y"] <= intervals[f"hi_{arm}"])).astype(float)})
        rows.append((arm, "day_pooled_coverage", mt.summarize(ps, covered)["day_pooled_coverage"], np.nan, np.nan))
    return pd.DataFrame(rows, columns=["arm", "metric", "estimate", "ci_lo", "ci_hi"])


def contrast_table(per_site, n_boot=4000, seed=0):
    rows = []
    for a, b in CONTRAST_PAIRS:
        pa = per_site[per_site["arm"] == a]
        pb = per_site[per_site["arm"] == b]
        for col in CONTRAST_COLS:
            d, lo, hi = mt.paired_site_bootstrap(pa, pb, col, n_boot=n_boot, seed=seed)
            rows.append((a, b, col, d, lo, hi))
    return pd.DataFrame(rows, columns=["first", "second", "column", "delta", "ci_lo", "ci_hi"])


def florida_table(per_site):
    return per_site[per_site["site_id"].isin(FLORIDA)].reset_index(drop=True)


# scoring
def get(summary, arm, metric):
    r = summary[(summary["arm"] == arm) & (summary["metric"] == metric)]
    return float(r["estimate"].iloc[0])


def get_contrast(contrasts, first, second, column):
    r = contrasts[(contrasts["first"] == first) & (contrasts["second"] == second) & (contrasts["column"] == column)]
    return r.iloc[0]


def _name(cell):
    return f"{cell[0]}_{cell[1]}"


def score_p1(cells):
    vals, ok = [], True
    for c in [c for c in cells if c[0] == "spatial"]:
        for a in ("A4", "A5", "A9"):
            v = get(cells[c]["summary"], a, "site_weighted_coverage")
            vals.append(f"{_name(c)}:{a}={v:.3f}")
            ok &= (0.87 - TOL <= v <= 0.93 + TOL)
    return (ok if vals else None), "all in [0.87,0.93]? " + " ".join(vals)


def score_p2(cells):
    vals, ok = [], True
    for c in cells:
        for a in ("A1", "A2"):
            v = get(cells[c]["summary"], a, "site_weighted_coverage")
            vals.append(f"{_name(c)}:{a}={v:.3f}")
            ok &= v < 0.85
    return (ok if vals else None), "all < 0.85? " + " ".join(vals)


def score_p3(cells):
    tas = [c for c in cells if c[0] == "TA40"]
    if not tas:
        return None, "NOT SCORED (no TA40 cells)"
    vals, ok = [], False
    for c in tas:
        sp = ("spatial", c[1])
        if sp not in cells:
            return None, f"NOT SCORED (no spatial {c[1]} cell for the share comparison)"
        for a in ("A4", "A5", "A9"):
            cov = get(cells[c]["summary"], a, "site_weighted_coverage")
            sh_t = get(cells[c]["summary"], a, "share_sites_below")
            sh_s = get(cells[sp]["summary"], a, "share_sites_below")
            hit = cov < 0.87 and sh_t > sh_s
            ok |= hit
            vals.append(f"{_name(c)}:{a} cov={cov:.3f} share_TA40={sh_t:.3f} share_spatial={sh_s:.3f}{' *' if hit else ''}")
    return ok, "some arm cov<0.87 AND higher share<0.80 than spatial (*)? " + " | ".join(vals)


def score_p4(cells):
    vals, ok = [], True
    for c in [c for c in cells if c[0] == "spatial"]:
        v = get(cells[c]["summary"], "A4", "p10_site_coverage")
        vals.append(f"{_name(c)}:A4 p10={v:.3f}")
        ok &= v < 0.75
    return (ok if vals else None), "all < 0.75? " + " ".join(vals)


def score_p5(cells):
    vals, ok = [], True
    for c in [c for c in cells if c[1] == "GPP"]:
        for a in ("A5", "A9"):
            w = get_contrast(cells[c]["contrasts"], "A4", a, "mean_width")
            cv = get_contrast(cells[c]["contrasts"], "A4", a, "coverage")
            vals.append(f"{_name(c)}:{a} dwidth={w['delta']:.4g} CI[{w['ci_lo']:.4g},{w['ci_hi']:.4g}] "
                        f"dcov={cv['delta']:.4f}")
            ok &= bool(w["ci_hi"] < 0) and bool(cv["delta"] >= -0.01 - TOL)
    return (ok if vals else None), "width CI wholly < 0 and dcov >= -0.01? " + " | ".join(vals)


def red_line(summary):
    """Arms other than A0 with mean width >= A0's AND site-weighted coverage <= A0's. Returns list of (arm, w, cov)."""
    w0, c0 = get(summary, "A0", "mean_width"), get(summary, "A0", "site_weighted_coverage")
    bad = []
    for a in ARMS:
        if a == "A0":
            continue
        w, c = get(summary, a, "mean_width"), get(summary, a, "site_weighted_coverage")
        if w >= w0 and c <= c0:
            bad.append((a, w, c))
    return bad
