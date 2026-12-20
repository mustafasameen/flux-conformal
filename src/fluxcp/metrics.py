"""Site-level coverage and width metrics with site bootstrap."""
from __future__ import annotations

import numpy as np
import pandas as pd


def per_site_table(df, site_col, y_col, lo_col, hi_col) -> pd.DataFrame:
    """One row per site: n_days, coverage, mean_width, mean_abs_y, rel_width."""
    d = pd.DataFrame({
        "site_id": df[site_col].to_numpy(),
        "cov": ((df[y_col] >= df[lo_col]) & (df[y_col] <= df[hi_col])).to_numpy(float),
        "w": (df[hi_col] - df[lo_col]).to_numpy(float),
        "ay": df[y_col].abs().to_numpy(float),
    })
    t = d.groupby("site_id", sort=True).agg(
        n_days=("cov", "size"), coverage=("cov", "mean"),
        mean_width=("w", "mean"), mean_abs_y=("ay", "mean"),
    ).reset_index()
    t["rel_width"] = np.where(t["mean_abs_y"] == 0, np.nan,
                              t["mean_width"] / t["mean_abs_y"].replace(0, np.nan))
    return t


def summarize(per_site, day_level_df=None, thresh=0.80) -> dict:
    """Site-weighted summary; day_pooled_coverage uses day_level_df['covered'] if
    given, else n_days weighting of per-site coverage (equivalent)."""
    cov = per_site["coverage"].to_numpy(float)
    if day_level_df is not None and "covered" in day_level_df:
        day_cov = float(np.mean(day_level_df["covered"].to_numpy(float)))
    else:
        day_cov = float(np.average(cov, weights=per_site["n_days"].to_numpy(float)))
    return {
        "site_weighted_coverage": float(cov.mean()),
        "day_pooled_coverage": day_cov,
        "p10_site_coverage": float(np.percentile(cov, 10)),
        "share_sites_below": float(np.mean(cov < thresh)),
        "mean_width": float(per_site["mean_width"].mean()),
        "mean_rel_width": float(np.nanmean(per_site["rel_width"].to_numpy(float))),
        "n_sites": int(len(per_site)),
    }


def site_bootstrap(per_site, stat_fn, n_boot=4000, seed=0):
    """Resample sites with replacement; returns (estimate, 2.5%, 97.5%)."""
    rng = np.random.default_rng(seed)
    n = len(per_site)
    est = float(stat_fn(per_site))
    vals = np.empty(n_boot)
    for b in range(n_boot):
        vals[b] = stat_fn(per_site.iloc[rng.integers(0, n, n)])
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return est, float(lo), float(hi)


def paired_site_bootstrap(per_site_a, per_site_b, column, n_boot=4000, seed=0):
    """Paired bootstrap of mean(b[column]) - mean(a[column]) over shared sites."""
    a = per_site_a.sort_values("site_id").reset_index(drop=True)
    b = per_site_b.sort_values("site_id").reset_index(drop=True)
    assert a["site_id"].tolist() == b["site_id"].tolist(), "site sets differ"
    va, vb = a[column].to_numpy(float), b[column].to_numpy(float)
    n = len(a)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, (n_boot, n))
    deltas = vb[idx].mean(axis=1) - va[idx].mean(axis=1)
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    return float(vb.mean() - va.mean()), float(lo), float(hi)


def interval_score(y, lo, hi, alpha):
    """Mean Gneiting-Raftery (2007) interval score."""
    y, lo, hi = (np.asarray(v, dtype=float) for v in (y, lo, hi))
    sc = (hi - lo) + 2 / alpha * np.maximum(lo - y, 0) + 2 / alpha * np.maximum(y - hi, 0)
    return float(sc.mean())
