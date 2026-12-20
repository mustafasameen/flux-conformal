"""Stage 03e: locality in TESSERA embedding space, per-day RLCP, floored-width scoring and width matching.

Tower vectors E (TESSERA PCs), C (climate/phenology drivers), S (E shuffled across towers); a geographically or
embedding-weighted HCP wrapper that gives towers without a vector the site-equal threshold; RLCP with ONE (x~, U) draw per
TEST DAY and an explicit empty-set rule; widths floored at 0 everywhere. No test response enters any vector,
bandwidth, weight or control constant: every builder here takes a test frame without the response column and asserts it.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import conformal as cf
from . import controls as ct
from . import evaluate as ev
from . import metrics as mt
from . import rlcp
from .controls import _TOL, _raw

DRIVER_COLS = ["EVI", "LST_Day", "LST_Night", "NDWI_SWIR2", "NIRv", "SW_IN", "SW_IN_POT", "SW_IN_POT_daily", "TA", "VPD",
               "dSW_IN_POT", "dSW_IN_POT_daily"]
PC_COLS = [f"pc_{i:02d}" for i in range(16)]
RESPONSE_COLS = ("y", "GPP", "ET", "NEE")
ALPHA = 0.10
DELTA5 = ["US-Sne", "US-Snf", "US-Tw1", "US-Tw3", "US-Tw4"]


# ------------------------------------------------------------------ no-response guard (documents the registered invariant)
def assert_no_response(df, allowed=None, what="frame"):
    """no flux response of a test tower enters any vector, bandwidth, weight or control constant.
    The frames handed to the vector builders and to every interval builder must not carry a response column; with
    `allowed`, they may carry only site_id/date and those columns."""
    bad = [c for c in df.columns if c in RESPONSE_COLS]
    assert not bad, f"{what} carries response column(s) {bad}: a response would enter a vector/bandwidth/weight/control"
    if allowed is not None:
        extra = set(df.columns) - {"site_id", "date"} - set(allowed)
        assert not extra, f"{what} has columns outside the allowed set: {sorted(extra)}"


# ------------------------------------------------------------------ tower vectors
def tessera_vectors(emb, missing_pairs=(), pc_cols=PC_COLS):
    """E before z-scoring: mean of pc_00..pc_15 over a tower's valid (site_id, emb_year) pairs, each pair once.
    A pair is identified by its PC vector (stage 04b writes one constant vector per pair to every daily row, and zeros for a
    pair with no TESSERA vector, listed in the manifest as 'site|year'); all-zero pairs are the missing ones and are excluded.
    The towers carrying zero pairs must equal the towers named in the manifest's missing list (else ValueError).
    Returns (DataFrame indexed by site_id with NaN rows for towers without a valid pair, info)."""
    assert_no_response(emb, allowed=pc_cols, what="embedding frame")
    d = emb[["site_id"] + list(pc_cols)]
    X = d[list(pc_cols)].to_numpy(float)
    zero = (X == 0).all(axis=1) | ~np.isfinite(X).all(axis=1)
    from_manifest = {p.rsplit("|", 1)[0] for p in missing_pairs}
    from_data = set(d.loc[zero, "site_id"])
    if from_manifest != from_data:
        raise ValueError(f"missing towers differ: manifest-only {sorted(from_manifest - from_data)[:5]}, "
                         f"zero-vector-only {sorted(from_data - from_manifest)[:5]}")
    valid = d[~zero].drop_duplicates()
    npairs = valid.groupby("site_id").size()
    E = valid.groupby("site_id")[list(pc_cols)].mean().reindex(sorted(set(d["site_id"])))
    info = {"n_towers": int(E.shape[0]), "n_towers_without_vector": int(E.isna().any(axis=1).sum()),
            "towers_without_vector": sorted(E.index[E.isna().any(axis=1)]), "n_valid_pairs": int(npairs.sum()),
            "n_missing_pair_entries_manifest": len(list(missing_pairs))}
    return E, info


def driver_vectors(daily_drivers, cols=DRIVER_COLS):
    """C before z-scoring: mean of the 12 driver columns over all of a tower's days (no responses)."""
    assert_no_response(daily_drivers, allowed=cols, what="driver frame")
    return daily_drivers.groupby("site_id")[list(cols)].mean()


def zscore_nontest(V, nontest_sites):
    """z-score every row with the mean and sd (ddof 0, sd <= 1e-8 -> 1) of the NON-test towers that have a vector."""
    ref = V.loc[[s for s in nontest_sites if s in V.index]].dropna()
    mu = ref.mean(axis=0)
    sd = ref.std(axis=0, ddof=0)
    sd = sd.where(sd > 1e-8, 1.0)
    return (V - mu) / sd


def shuffle_vectors(V, seed=0, perm=None):
    """S: the vectors of towers that have one, permuted across those towers (sorted site_id order) with
    numpy default_rng(seed).permutation. Towers without a vector stay without one. perm='identity' or an index array
    overrides the draw (tests)."""
    have = sorted(V.index[V.notna().all(axis=1)])
    if perm is None:
        perm = np.random.default_rng(seed).permutation(len(have))
    elif isinstance(perm, str) and perm == "identity":
        perm = np.arange(len(have))
    S = V.copy()
    S.loc[have] = V.loc[have].to_numpy()[np.asarray(perm)]
    return S


def scenario_vectors(emb, missing_pairs, drivers, nontest_sites, shuffle_perm=None):
    """E, C, S for one scenario, each z-scored with the non-test towers' statistics (S is the permuted z-scored E)."""
    E0, einfo = tessera_vectors(emb, missing_pairs)
    C0 = driver_vectors(drivers)
    E = zscore_nontest(E0, nontest_sites)
    C = zscore_nontest(C0, nontest_sites)
    S = shuffle_vectors(E, seed=0, perm=shuffle_perm)
    return {"E": E, "C": C, "S": S}, einfo


def fill_calibration(V, calib_sites):
    """Calibration towers without a vector sit at 0 (the non-test mean after z-scoring; stage 04b's convention for a pair
    with no vector) and are reported; towers outside the calibration set are left as they are. Returns (V', filled)."""
    V2 = V.reindex(sorted(set(V.index) | set(calib_sites))).copy()
    filled = [s for s in calib_sites if V2.loc[s].isna().any()]
    for s in filled:
        V2.loc[s] = 0.0
    return V2, filled


# ------------------------------------------------------------------ HCP with vectors, towers without a vector use site-equal
def weighted_with_vectors(calib, test, sites, V, alpha=ALPHA, k_nn=20, score="cqr_qrf"):
    """ct.geo_weighted_intervals(..., site_vectors=V) for test towers that have a finite vector; a test tower without one
    gets the site-equal threshold (counted, listed). Returns (lo, hi, info) in the row order of `test`."""
    assert_no_response(test, what="test frame")
    tsite = test["site_id"].to_numpy()
    has = np.array([(s in V.index) and bool(np.isfinite(V.loc[s].to_numpy(float)).all()) for s in tsite])
    sc = rlcp._scores(calib, score)
    q_fb = cf.calibrate(sc, calib["site_id"].to_numpy(), alpha, "site_equal")
    lo, hi = np.empty(len(test)), np.empty(len(test))
    info = {"k_nn": k_nn, "score": score, "n_fallback": 0, "fallback_towers": [], "missing_vector_towers": sorted(set(tsite[~has])),
            "b": {}, "sum_beta": {}}
    if has.any():
        l1, h1, i1 = ct.geo_weighted_intervals(calib, test[has].reset_index(drop=True), sites, alpha, k_nn, score,
                                               mode="hcp", site_vectors=V)
        lo[has], hi[has] = l1, h1
        info.update(n_fallback=i1["n_fallback"], fallback_towers=i1["fallback_towers"], b=i1["b_km"], sum_beta=i1["sum_beta"],
                    q_by_tower=i1["q_by_tower"])
    if (~has).any():
        l2, h2 = rlcp._intervals_from_q(test[~has].reset_index(drop=True), q_fb, score)
        lo[~has], hi[~has] = l2, h2
    info["n_site_equal_missing_vector"] = len(info["missing_vector_towers"])
    return lo, hi, info


# ------------------------------------------------------------------ per-day RLCP, fast and exact
class CalibIndex:
    """Calibration scores sorted once; CT[p, k] = number of tower k's scores among the first p+1 sorted scores."""

    def __init__(self, calib, score="cqr_qrf", alpha=ALPHA):
        self.score, self.alpha = score, alpha
        sc = rlcp._scores(calib, score)
        csite = calib["site_id"].to_numpy()
        self.usites, codes, counts = np.unique(csite, return_inverse=True, return_counts=True)
        self.counts = counts.astype(float)
        self.codes = codes
        self.order = np.argsort(sc, kind="stable")
        self.s_sorted = sc[self.order]
        P, K = len(sc), len(self.usites)
        CT = np.zeros((P, K), dtype=np.int32)
        CT[np.arange(P), codes[self.order]] = 1
        np.cumsum(CT, axis=0, out=CT)
        self.CT = CT
        self.q_fallback = cf.calibrate(sc, csite, alpha, "site_equal")


def tower_masses(idx, Xc, xj, h, z):
    """Per test day (rows of z), the calibration towers' per-row mass A[i,k] = r_ik / n_k (r_ik = u_k/u_t, exact ratio, no
    overflow, h = inf gives equal masses) and the normaliser D_i = sum_k r_ik + 1 (the test mass is 1 in the same units)."""
    a = Xc - xj
    sq = (a * a).sum(axis=1)
    with np.errstate(over="ignore", invalid="ignore"):
        if np.isinf(h):
            expo = np.zeros((z.shape[0], a.shape[0]))
        else:
            expo = (z @ a.T) / h - sq / (2.0 * h * h)
        r = np.exp(expo)
    return r / idx.counts, r.sum(axis=1) + 1.0


def search_positions(CT, A, D, level):
    """For every day i, the smallest sorted position p with cum_i(p) = sum_k A[i,k] CT[p,k] / D_i >= level_i, by binary search
    (each probe costs O(K) per day). Returns (positions, reachable); unreachable days get position P-1."""
    P = CT.shape[0]
    m = len(D)
    lo = np.zeros(m, dtype=np.int64)
    hi = np.full(m, P - 1, dtype=np.int64)
    reach = (A * CT[P - 1]).sum(axis=1) / D >= level
    while True:
        act = lo < hi
        if not act.any():
            break
        mid = (lo + hi) // 2
        ok = (A * CT[mid]).sum(axis=1) / D >= level
        hi = np.where(act & ok, mid, hi)
        lo = np.where(act & ~ok, mid + 1, lo)
    return lo, reach


def rlcp_tower_days(idx, Xc, xj, h, z, U, alpha=ALPHA):
    """One test tower, all its days. Level 1 - alpha - (1 - U) w_t with w_t = 1/D. Empty rule: level <= 0 -> empty set.
    Otherwise the threshold is the smallest calibration score whose weighted cumulative mass reaches level - tol; if none does
    the site-equal threshold is used (fallback)."""
    A, D = tower_masses(idx, Xc, xj, h, z)
    level0 = (1.0 - alpha) - (1.0 - U) / D
    empty = level0 <= 0.0
    pos, reach = search_positions(idx.CT, A, D, level0 - _TOL)
    fb = ~reach & ~empty
    q = np.where(fb, idx.q_fallback, idx.s_sorted[pos])
    q = np.where(empty, np.nan, q)
    return {"q": q, "empty": empty, "fallback": fb, "w_t": 1.0 / D, "level": level0, "A": A, "D": D}


def rlcp_perday(calib, test, V, h, alpha=ALPHA, seed=0, force_U=None, idx=None):
    """RLCP with ONE (x~, U) draw per test DAY (Hore and Barber's per-point randomisation), bandwidth h in the space of V
    (rows = site_id, any dimension d). From one default_rng(seed), towers in sorted site_id order, days in date order within
    the tower: Z ~ N(0, I_d) of shape (days, d) then U ~ Unif(0,1) of shape (days,). A test tower without a finite vector
    gets the site-equal threshold on every day (counted; its draws are still consumed). Returns arrays in the row order of
    `test`: q (NaN where empty), empty, fallback, site_equal_missing; and an info dict."""
    assert_no_response(test, what="test frame")
    idx = idx if idx is not None else CalibIndex(calib, "cqr_qrf", alpha)
    Xc = V.loc[idx.usites].to_numpy(float)
    if not np.isfinite(Xc).all():
        raise ValueError("calibration towers without a finite vector")
    d = Xc.shape[1]
    tsite = test["site_id"].to_numpy()
    dates = test["date"].to_numpy()
    n = len(test)
    q = np.full(n, np.nan)
    empty = np.zeros(n, bool)
    fb = np.zeros(n, bool)
    miss = np.zeros(n, bool)
    w_t = np.full(n, np.nan)
    rng = np.random.default_rng(seed)
    per_tower = {}
    for j in sorted(set(tsite)):
        rows = np.nonzero(tsite == j)[0]
        rows = rows[np.argsort(dates[rows], kind="stable")]
        m = len(rows)
        z = rng.standard_normal((m, d))
        u = rng.random(m)
        if force_U is not None:
            u = np.full(m, float(force_U))
        xj = V.loc[j].to_numpy(float) if j in V.index else None
        if xj is None or not np.isfinite(xj).all():
            miss[rows] = True
            q[rows] = idx.q_fallback
            per_tower[j] = {"n_days": m, "n_empty": 0, "n_fallback": 0, "site_equal_missing_vector": True, "w_t_median": None}
            continue
        o = rlcp_tower_days(idx, Xc, xj, h, z, u, alpha)
        q[rows], empty[rows], fb[rows], w_t[rows] = o["q"], o["empty"], o["fallback"], o["w_t"]
        per_tower[j] = {"n_days": m, "n_empty": int(o["empty"].sum()), "n_fallback": int(o["fallback"].sum()),
                        "site_equal_missing_vector": False, "w_t_median": float(np.median(o["w_t"]))}
    info = {"h": float(h), "seed": int(seed), "dim": d, "n_days": n, "n_empty_days": int(empty.sum()),
            "n_fallback_days": int(fb.sum()), "n_site_equal_missing_vector_days": int(miss.sum()),
            "per_tower": per_tower, "q_site_equal": float(idx.q_fallback)}
    return q, empty, fb, miss, info


def intervals_from_q(test, q, empty):
    """CQR interval [q05 - q, q95 + q]; an empty day becomes the zero-width point at the interval's centre, flagged empty."""
    tlo, thi = _raw("qrf_q05", "qrf_q95", test)
    centre = 0.5 * (tlo + thi)
    lo = np.where(empty, centre, tlo - q)
    hi = np.where(empty, centre, thi + q)
    return lo, hi


# ------------------------------------------------------------------ floored widths, empty sets, per-site metrics
def normalise_floored(lo, hi, empty=None):
    """Widths floored at 0: an empty set (flag) or an inverted interval (hi < lo) becomes the zero-width point at its
    midpoint and is flagged `bad` (never covered). Returns (lo', hi', bad)."""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    bad = (hi < lo) if empty is None else (np.asarray(empty, bool) | (hi < lo))
    mid = 0.5 * (lo + hi)
    return np.where(bad, mid, lo), np.where(bad, mid, hi), bad


def add_arm(iv, arm, lo, hi, empty=None):
    lo2, hi2, bad = normalise_floored(lo, hi, empty)
    iv[f"lo_{arm}"], iv[f"hi_{arm}"], iv[f"empty_{arm}"] = lo2, hi2, bad


def per_site_arm_floored(iv, arm, alpha=ALPHA):
    """Per-site table in ct.per_site_arm's layout, floored widths; an empty/inverted day is never covered."""
    lo, hi, bad = iv[f"lo_{arm}"].to_numpy(float), iv[f"hi_{arm}"].to_numpy(float), iv[f"empty_{arm}"].to_numpy(bool)
    y = iv["y"].to_numpy(float)
    cov = ((y >= lo) & (y <= hi) & ~bad).astype(float)
    d = pd.DataFrame({"site_id": iv["site_id"].to_numpy(), "y": y, "lo": lo, "hi": hi, "cov": cov, "w": hi - lo, "ay": np.abs(y)})
    t = d.groupby("site_id", sort=True).agg(n_days=("cov", "size"), coverage=("cov", "mean"), mean_width=("w", "mean"),
                                            mean_abs_y=("ay", "mean")).reset_index()
    sc = {sid: mt.interval_score(g["y"], g["lo"], g["hi"], alpha) for sid, g in d.groupby("site_id", sort=True)}
    t["interval_score"] = t["site_id"].map(sc)
    t["rel_width"] = np.where(t["mean_abs_y"] == 0, np.nan, t["mean_width"] / t["mean_abs_y"].replace(0, np.nan))
    t.insert(0, "arm", arm)
    return t[["arm", "site_id", "n_days", "coverage", "mean_width", "mean_abs_y", "rel_width", "interval_score"]]


def mean_floored_width(iv, arm):
    """Site-weighted mean of floored daily widths (mean over towers of the tower's mean width). Uses no response."""
    w = (iv[f"hi_{arm}"] - iv[f"lo_{arm}"]).to_numpy(float)
    return float(pd.Series(w).groupby(iv["site_id"].to_numpy(), sort=True).mean().mean())


def width_matched_floored(test, target, alpha=None):
    """Uniform control [q05 - c, q95 + c], one c per cell, bisection so that the site-weighted mean of max(0, hi - lo) equals
    `target` to 1e-9. Uses test predictions only. A row with width < 0 collapses to its centre and is flagged bad.
    Returns (lo, hi, c, bad)."""
    assert_no_response(test, what="test frame")
    if target < 0:
        raise ValueError("target width must be >= 0")
    _, codes = np.unique(test["site_id"].to_numpy(), return_inverse=True)
    n = int(codes.max()) + 1
    blo, bhi = _raw("qrf_q05", "qrf_q95", test)
    w0 = bhi - blo
    cnt = np.bincount(codes, minlength=n)

    def f(c):
        return float((np.bincount(codes, weights=np.maximum(w0 + 2.0 * c, 0.0), minlength=n) / cnt).mean())

    lo = -0.5 * float(w0.max()) - 1.0
    hi = max(1.0, float(target))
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
    lo_i, hi_i, bad = normalise_floored(blo - c, bhi + c)
    return lo_i, hi_i, float(c), bad


def apply_width_matched(iv, test, arms):
    """G_wm for every arm in `arms`: target = G's floored site-weighted mean width. Asserts the 1e-9 match."""
    info = {}
    for g in arms:
        target = mean_floored_width(iv, g)
        lo, hi, c, bad = width_matched_floored(test, target)
        add_arm(iv, f"{g}_wm", lo, hi, bad)
        got = mean_floored_width(iv, f"{g}_wm")
        info[f"{g}_wm"] = {"target_mean_width": target, "achieved_mean_width": got, "c": c, "abs_err": abs(got - target),
                           "n_collapsed_rows": int(bad.sum())}
        assert abs(got - target) <= 1e-9, f"width match failed for {g}_wm: {got} vs {target}"
    return info


# ------------------------------------------------------------------ the arms of one cell
ARMS_GEO = {"A8q": 20, "A8q_k10": 10}
ARMS_VEC = {"A8qe": "E", "A8qc": "C", "A8qs": "S"}
ARMS_RLCP = ("A8qr_d", "A8qer_d")
BASE_ARMS = list(ARMS_GEO) + list(ARMS_VEC) + list(ARMS_RLCP)
ALL_ARMS = BASE_ARMS + [f"{g}_wm" for g in BASE_ARMS]
WM_OF = {g: f"{g}_wm" for g in BASE_ARMS}
SEEDS = (0, 1, 2, 3, 4)


def build_intervals(calib, test, sites, vecs, alpha=ALPHA, seeds=SEEDS, ess=20):
    """All non-control arms of a cell. calib = fold-fit rows of non-test towers; test = full-fit rows WITHOUT a response column.
    vecs = scenario_vectors(...)[0] (z-scored, NaN rows for towers without a vector). Returns (iv, info, runs) with
    runs[(arm, seed)] = (q, empty, fallback, site_equal_missing, info) for the per-day arms."""
    assert_no_response(test, what="test frame")
    iv = test[["site_id", "date"]].reset_index(drop=True).copy()
    info = {}
    for arm, k in ARMS_GEO.items():
        lo, hi, info[arm] = ct.geo_weighted_intervals(calib, test, sites, alpha, k, "cqr_qrf", mode="hcp")
        iv[f"raw_lo_{arm}"], iv[f"raw_hi_{arm}"] = lo, hi  # signed, as stage 03c scores them (REPRO diagnosis only)
        add_arm(iv, arm, lo, hi)
    cal_sites = sorted(calib["site_id"].unique())
    filled_all, V_fill = {}, {}
    for key in ("E", "C", "S"):
        V_fill[key], filled_all[key] = fill_calibration(vecs[key], cal_sites)
    for arm, key in ARMS_VEC.items():
        lo, hi, info[arm] = weighted_with_vectors(calib, test, sites, V_fill[key], alpha, 20, "cqr_qrf")
        add_arm(iv, arm, lo, hi)
    coords = sites.drop_duplicates("site_id").set_index("site_id")
    xyz = pd.DataFrame(rlcp.sphere_xyz(coords["tower_lat"].to_numpy(float), coords["tower_lon"].to_numpy(float)),
                       index=coords.index)
    idx = CalibIndex(calib, "cqr_qrf", alpha)
    spaces = {"A8qr_d": xyz, "A8qer_d": V_fill["E"]}
    hs = {a: rlcp.kish_bandwidth(V.loc[idx.usites].to_numpy(float), ess) for a, V in spaces.items()}
    runs = {}
    for arm, V in spaces.items():
        for s in seeds:
            runs[(arm, s)] = rlcp_perday(calib, test, V, hs[arm], alpha, seed=s, idx=idx)
        q, empty, fb, miss, ri = runs[(arm, seeds[0])]
        lo, hi = intervals_from_q(test, q, empty)
        add_arm(iv, arm, lo, hi, empty)
        info[arm] = {"h": hs[arm], "ess": ess, "seed": int(seeds[0]), **{k: v for k, v in ri.items() if k != "h"}}
    info["_filled_calibration_towers"] = filled_all
    return iv, info, runs


def seed_table(runs, test_y, test, alpha=ALPHA):
    """Per (arm, seed): site-weighted coverage, deficit, Delta-5 coverage, empty and fallback day counts, mean width."""
    rows = []
    for (arm, s), (q, empty, fb, miss, ri) in sorted(runs.items()):
        lo, hi = intervals_from_q(test, q, empty)
        tmp = pd.DataFrame({"site_id": test["site_id"].to_numpy(), "y": np.asarray(test_y, float)})
        add_arm(tmp, "x", lo, hi, empty)
        p = per_site_arm_floored(tmp, "x", alpha)
        d5 = p[p["site_id"].isin(DELTA5)]["coverage"]
        rows.append((arm, s, float(p["coverage"].mean()), deficit(p), float(d5.mean()) if len(d5) else np.nan, int(len(d5)),
                     float(p["mean_width"].mean()), int(empty.sum()), int(fb.sum()), int(miss.sum())))
    return pd.DataFrame(rows, columns=["arm", "seed", "site_weighted_coverage", "mean_deficit", "delta5_coverage", "n_delta5",
                                       "mean_width", "n_empty_days", "n_fallback_days", "n_site_equal_missing_vector_days"])


# ------------------------------------------------------------------ summary and contrasts (as stage 03d, parametrised)
MEAN_STATS = {"site_weighted_coverage": "coverage", "mean_width": "mean_width", "interval_score": "interval_score",
              "mean_deficit": "deficit"}
CELL_STATS = {
    "mean_deficit": lambda c: np.maximum(0.0, 0.90 - c).mean(axis=-1),
    "p10_site_coverage": lambda c: np.percentile(c, 10, axis=-1),
    "share_below_080": lambda c: (c < 0.80).mean(axis=-1)}


def deficit(p):
    return float(np.maximum(0.0, 0.90 - p["coverage"].to_numpy(float)).mean())


def summary_with_geo(ps_all, arms, cmap, n_boot, seed):
    stats = dict(ev._STATS)
    stats["mean_deficit"] = deficit
    rows = []
    for arm in arms:
        ps = ps_all[ps_all["arm"] == arm].reset_index(drop=True)
        ps = ps.assign(deficit=np.maximum(0.0, 0.90 - ps["coverage"].to_numpy(float)))
        for metric, fn in stats.items():
            est, lo, hi = mt.site_bootstrap(ps, fn, n_boot=n_boot, seed=seed)
            if metric in MEAN_STATS:
                _, glo, ghi = ct.cluster_bootstrap(ps, MEAN_STATS[metric], cmap, n_boot=n_boot, seed=seed)
            else:
                _, glo, ghi = ct.cluster_bootstrap_stat(ps, fn, cmap, n_boot=n_boot, seed=seed)
            rows.append((arm, metric, est, lo, hi, glo, ghi))
        rows.append((arm, "share_below_080", float(np.mean(ps["coverage"].to_numpy(float) < 0.80)), np.nan, np.nan, np.nan, np.nan))
        day = float(np.average(ps["coverage"], weights=ps["n_days"]))
        rows.append((arm, "day_pooled_coverage", day, np.nan, np.nan, np.nan, np.nan))
    s = pd.DataFrame(rows, columns=["arm", "metric", "estimate", "ci_lo", "ci_hi", "ci_lo_geo", "ci_hi_geo"])
    dup = s[s["metric"] == "share_sites_below"].set_index("arm")
    m = s["metric"] == "share_below_080"
    for col in ("ci_lo", "ci_hi", "ci_lo_geo", "ci_hi_geo"):
        s.loc[m, col] = s.loc[m, "arm"].map(dup[col]).to_numpy()
    return s


def paired_cell_stats(cov_a, cov_b, codes, n_boot, seed):
    n = len(cov_a)
    rng = np.random.default_rng(seed)
    out = {}
    if codes is None:
        idx = rng.integers(0, n, (n_boot, n))
        for k, fn in CELL_STATS.items():
            d = fn(cov_b[idx]) - fn(cov_a[idx])
            out[k] = (float(fn(cov_b) - fn(cov_a)), *map(float, np.percentile(d, [2.5, 97.5])))
        return out
    nc = int(codes.max()) + 1
    members = [np.nonzero(codes == c)[0] for c in range(nc)]
    idx = rng.integers(0, nc, (n_boot, nc))
    vals = {k: np.empty(n_boot) for k in CELL_STATS}
    for b in range(n_boot):
        sel = np.concatenate([members[c] for c in idx[b]])
        for k, fn in CELL_STATS.items():
            vals[k][b] = fn(cov_b[sel]) - fn(cov_a[sel])
    for k, fn in CELL_STATS.items():
        out[k] = (float(fn(cov_b) - fn(cov_a)), *map(float, np.percentile(vals[k], [2.5, 97.5])))
    return out


def gain_difference(ps_all, g1, g2, cmap, n_boot, seed):
    """Paired by tower: delta = [D(g2) - D(g2_wm)] - [D(g1) - D(g1_wm)] with D the tower deficit max(0, 0.90 - coverage);
    E2 is g1 = A8qe, g2 = A8qs. Site bootstrap and 50-km cluster bootstrap. Returns (delta, lo, hi, lo_geo, hi_geo)."""
    def dv(arm):
        p = ps_all[ps_all["arm"] == arm].sort_values("site_id").reset_index(drop=True)
        return p, np.maximum(0.0, 0.90 - p["coverage"].to_numpy(float))
    p1, a = dv(g1)
    _, b = dv(f"{g1}_wm")
    p2, c = dv(g2)
    _, d = dv(f"{g2}_wm")
    assert p1["site_id"].tolist() == p2["site_id"].tolist()
    v = (c - d) - (a - b)
    n = len(v)
    idx = np.random.default_rng(seed).integers(0, n, (n_boot, n))
    lo, hi = np.percentile(v[idx].mean(axis=1), [2.5, 97.5])
    codes, _ = pd.factorize(p1["site_id"].map(cmap))
    _, glo, ghi = ct._boot_mean(v, codes, n_boot, seed)
    return float(v.mean()), float(lo), float(hi), float(glo), float(ghi)
