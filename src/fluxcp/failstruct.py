"""Stage 06a logic (, analyses A0, A1, A3): the structure of tower-level coverage failure. Pure functions, no I/O.

A "day table" has columns site_id, date, y, lo, hi (and optionally empty, bool; an inverted interval lo > hi counts as empty).
Coverage = share of a tower's days with lo <= y <= hi; an empty day is never covered (as locality.per_site_arm_floored).
Deficit D = mean over towers of max(0, 0.9 - coverage); excess E = mean of max(0, coverage - 0.9); mean coverage = 0.9 + E - D.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .cbtest import tower_bootstrap

TARGET = 0.90
ALPHA = 0.10
THRESHOLDS = (0.80, 0.70)
ONE_SIDED = 0.75
N_BOOT = 4000


# ------------------------------------------------------------------ day-level indicators
def day_flags(d):
    """Per-day boolean arrays: covered, lower (y < lo), upper (y > hi), other (empty/inverted interval, missed)."""
    y, lo, hi = (d[c].to_numpy(float) for c in ("y", "lo", "hi"))
    bad = lo > hi
    if "empty" in d:
        bad = bad | d["empty"].to_numpy(bool)
    cov = (y >= lo) & (y <= hi) & ~bad
    lower = ~cov & ~bad & (y < lo)
    upper = ~cov & ~bad & (y > hi)
    other = ~cov & ~lower & ~upper
    return cov, lower, upper, other


def tower_coverage(d):
    """Per-tower table: site_id, n_days, coverage (sorted by site_id)."""
    cov, _, _, _ = day_flags(d)
    t = pd.DataFrame({"site_id": d["site_id"].to_numpy(), "cov": cov.astype(float)}).groupby("site_id", sort=True)["cov"] \
        .agg(["size", "mean"]).reset_index()
    t.columns = ["site_id", "n_days", "coverage"]
    return t


def deficit_excess(coverage, target=TARGET):
    c = np.asarray(coverage, float)
    return float(np.maximum(0.0, target - c).mean()), float(np.maximum(0.0, c - target).mean())


# ------------------------------------------------------------------ A0 noise floor
def lag1_miss_autocorr(miss, dates):
    """Lag-1 autocorrelation (Pearson) of a tower's miss indicator over pairs of consecutive calendar dates. 0 if undefined."""
    dt = pd.to_datetime(pd.Series(np.asarray(dates)))
    order = np.argsort(dt.to_numpy(), kind="stable")
    m = np.asarray(miss, float)[order]
    t = dt.to_numpy()[order]
    ok = (t[1:] - t[:-1]) == np.timedelta64(1, "D")
    a, b = m[:-1][ok], m[1:][ok]
    if len(a) < 3 or a.std() == 0 or b.std() == 0:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def markov_params(rho, p=ALPHA):
    """Two-state chain with stationary miss probability p and lag-1 autocorrelation rho:
    P(miss | previous miss) = p + rho (1 - p), P(miss | previous ok) = p (1 - rho). rho is clipped to the feasible range."""
    rho = float(np.clip(rho, -p / (1 - p), 0.999))
    return p + rho * (1 - p), p * (1 - rho), rho


def simulate_coverage(n, rho, n_sim, rng, p=ALPHA, markov=True):
    """Coverage of n days under exact 1-p calibration, n_sim draws. markov=False: independent days (rho ignored)."""
    if not markov or rho == 0:
        return 1.0 - rng.binomial(n, p, n_sim) / n
    p11, p01, _ = markov_params(rho, p)
    u = rng.random((n_sim, n))
    s = u[:, 0] < p
    tot = s.astype(np.int64)
    for t in range(1, n):
        s = np.where(s, u[:, t] < p11, u[:, t] < p01)
        tot += s
    return 1.0 - tot / n


def floor_row(n, rho, n_sim, seed):
    """Expected deficit and share below 0.80 / 0.70 for one tower of n days: independent and Markov."""
    out = {}
    for name, mk in (("ind", False), ("markov", True)):
        c = simulate_coverage(int(n), rho, n_sim, np.random.default_rng([seed, int(n), 0 if not mk else 1]), markov=mk)
        out[f"floor_def_{name}"] = float(np.maximum(0.0, TARGET - c).mean())
        for th in THRESHOLDS:
            out[f"floor_lt{int(round(th * 100))}_{name}"] = float((c < th - 1e-12).mean())
    return out


def noise_floor_towers(d, n_sim=2000, seed=0):
    """Per-tower observed coverage, deficit, lag-1 miss autocorrelation and simulated floors. Towers with equal (n, rho) share one
    simulation (it depends on nothing else); the simulation seed is (seed, n, kind)."""
    cov, _, _, _ = day_flags(d)
    dd = pd.DataFrame({"site_id": d["site_id"].to_numpy(), "date": pd.to_datetime(d["date"]).to_numpy(), "miss": ~cov})
    rows, cache = [], {}
    for sid, g in dd.groupby("site_id", sort=True):
        n = len(g)
        rho = lag1_miss_autocorr(g["miss"].to_numpy(), g["date"].to_numpy())
        rho_eff = markov_params(rho)[2]
        key = (n, round(rho_eff, 6))
        if key not in cache:
            cache[key] = floor_row(n, rho_eff, n_sim, seed)
        c = 1.0 - float(g["miss"].mean())
        rows.append({"site_id": sid, "n_days": n, "coverage": c, "deficit": max(0.0, TARGET - c), "rho": rho, **cache[key]})
    return pd.DataFrame(rows)


def noise_floor_summary(t):
    """Site-equal observed values beside the floors (one row)."""
    r = {"n_towers": int(len(t)), "obs_D": float(t["deficit"].mean()), "mean_rho": float(t["rho"].mean())}
    for th in THRESHOLDS:
        k = int(round(th * 100))
        r[f"obs_lt{k}"] = float((t["coverage"] < th).mean())
    for name in ("ind", "markov"):
        r[f"floor_D_{name}"] = float(t[f"floor_def_{name}"].mean())
        for th in THRESHOLDS:
            k = int(round(th * 100))
            r[f"floor_lt{k}_{name}"] = float(t[f"floor_lt{k}_{name}"].mean())
    r["obs_minus_floor_markov"] = r["obs_D"] - r["floor_D_markov"]
    return r


# ------------------------------------------------------------------ A1 failure distribution
def _top(n, frac):
    return max(1, int(np.ceil(frac * n - 1e-12)))


def failure_distribution(tc, cmap):
    """tc: per-tower table (site_id, coverage); cmap: site_id -> cluster. One row. Worst towers = lowest coverage (ties by site_id);
    worst 10% / 20% = ceil(0.1 n) / ceil(0.2 n) towers; worst cluster = the cluster with the largest summed deficit."""
    t = tc.sort_values(["coverage", "site_id"], kind="stable").reset_index(drop=True)
    cov = t["coverage"].to_numpy(float)
    dfc = np.maximum(0.0, TARGET - cov)
    n = len(t)
    D, E = deficit_excess(cov)
    r = {"n_towers": n, "mean_coverage": float(cov.mean()), "D": D, "E": E,
         "identity_abs_err": abs(float(cov.mean()) - (TARGET + E - D)),
         "median_coverage": float(np.median(cov)), "p10_coverage": float(np.percentile(cov, 10)),
         "share_lt80": float((cov < 0.80).mean()), "share_lt70": float((cov < 0.70).mean())}
    tot = dfc.sum()
    for f in (0.10, 0.20):
        r[f"D_share_worst{int(f * 100)}"] = float(dfc[:_top(n, f)].sum() / tot) if tot > 0 else float("nan")
    r["D_without_worst_tower"] = float(dfc[1:].mean()) if n > 1 else float("nan")
    cl = t["site_id"].map(cmap)
    if cl.isna().any():
        raise KeyError("sites without a cluster: " + str(t["site_id"][cl.isna()].tolist()[:5]))
    sums = pd.Series(dfc).groupby(cl.to_numpy()).sum()
    cid = sums.idxmax()
    keep = (cl != cid).to_numpy()
    r["worst_cluster"] = str(cid)
    r["worst_cluster_n_towers"] = int((~keep).sum())
    r["D_without_worst_cluster"] = float(dfc[keep].mean()) if keep.any() else float("nan")
    return r


# ------------------------------------------------------------------ A3 direction
def direction_towers(d, center):
    """Per tower: n_days, coverage, p_minus (share of days with y < lo), p_plus (y > hi), p_other (empty interval, missed),
    one_sided_share = max(n_lower, n_upper) / n_misses, signed median residual median(y - center) / mean width (width floored at 0).
    center: per-day predicted centre (q05 + q95)/2 aligned with d's rows."""
    cov, lower, upper, other = day_flags(d)
    y = d["y"].to_numpy(float)
    w = np.maximum(0.0, d["hi"].to_numpy(float) - d["lo"].to_numpy(float))
    x = pd.DataFrame({"site_id": d["site_id"].to_numpy(), "cov": cov, "lo_": lower, "up_": upper, "ot_": other,
                      "res": y - np.asarray(center, float), "w": w})
    rows = []
    for sid, g in x.groupby("site_id", sort=True):
        n = len(g)
        nl, nu, no = int(g["lo_"].sum()), int(g["up_"].sum()), int(g["ot_"].sum())
        nm = nl + nu + no
        mw = float(g["w"].mean())
        rows.append({"site_id": sid, "n_days": n, "coverage": float(g["cov"].mean()), "p_minus": nl / n, "p_plus": nu / n,
                     "p_other": no / n, "n_miss": nm, "one_sided_share": (max(nl, nu) / nm) if nm else float("nan"),
                     "signed_resid": float(g["res"].median() / mw) if mw > 0 else float("nan")})
    return pd.DataFrame(rows)


def direction_summary(t, thr=0.80, frac=ONE_SIDED):
    """Among towers below thr coverage: the share where one tail holds >= frac of the misses; plus means over all towers."""
    low = t[t["coverage"] < thr]
    one = low["one_sided_share"] >= frac - 1e-12
    return {"n_towers": int(len(t)), "mean_p_minus": float(t["p_minus"].mean()), "mean_p_plus": float(t["p_plus"].mean()),
            "mean_p_other": float(t["p_other"].mean()), "median_signed_resid": float(t["signed_resid"].median()),
            "n_below80": int(len(low)), "n_below80_one_sided": int(one.sum()),
            "share_below80_one_sided": float(one.mean()) if len(low) else float("nan"),
            "n_below80_lower_tail": int((one & (low["p_minus"] >= low["p_plus"])).sum()),
            "n_below80_upper_tail": int((one & (low["p_minus"] < low["p_plus"])).sum())}


def productive_towers(d, center, q=0.75):
    """Per tower: coverage on the days whose predicted centre is >= the tower's own q-quantile (top quartile) and on its other days."""
    cov, _, _, _ = day_flags(d)
    x = pd.DataFrame({"site_id": d["site_id"].to_numpy(), "cov": cov.astype(float), "c": np.asarray(center, float)})
    rows = []
    for sid, g in x.groupby("site_id", sort=True):
        top = g["c"].to_numpy() >= np.quantile(g["c"].to_numpy(), q)
        if top.all() or not top.any():
            continue
        ct, co = float(g["cov"].to_numpy()[top].mean()), float(g["cov"].to_numpy()[~top].mean())
        rows.append({"site_id": sid, "n_top": int(top.sum()), "n_other": int((~top).sum()), "cov_top": ct, "cov_other": co, "diff": ct - co})
    return pd.DataFrame(rows)


def productive_summary(pt, n_boot=N_BOOT, seed=0):
    """Site-equal mean difference (top-quartile minus other days) with a tower-bootstrap 95% CI."""
    lo, hi = tower_bootstrap(pt["diff"].to_numpy(), n_boot=n_boot, seed=seed, level=95.0)
    return {"n_towers": int(len(pt)), "mean_cov_top": float(pt["cov_top"].mean()), "mean_cov_other": float(pt["cov_other"].mean()),
            "diff": float(pt["diff"].mean()), "ci_lo": lo, "ci_hi": hi}
