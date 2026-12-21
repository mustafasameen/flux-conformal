"""Stage 06c: carbon-water joint failure (J) and persistence of the error's sign (S). Pure functions, no file I/O.

Blocks, quarters and eligibility come from fluxcp.persist (call make_blocks with the tower's score s so the blocks are identical to A2's).
Score s = max(q05 - y, y - q95); coverage under threshold c is mean(s <= c); q_own is the 0.9 quantile of s (method 'higher').
"""
from __future__ import annotations

import numpy as np

from . import persist as ps

LEVEL = ps.LEVEL


# ------------------------------------------------------------------ S: sign of the error
def rel_bias(B, resid, width, block, quarters):
    """Quarter-standardised relative bias of one block: mean over kept quarters of mean(resid) divided by mean over kept quarters of
    mean(width). resid = y - qrf_q50, width = qrf_q95 - qrf_q05, both aligned with B's rows. NaN if quarters is None."""
    if quarters is None:
        return np.nan
    resid, width = np.asarray(resid, float), np.asarray(width, float)
    r, w = [], []
    for q in quarters:
        m = (B["blk"] == block) & (B["quarter"] == q)
        if not m.any():
            return np.nan
        r.append(resid[m].mean())
        w.append(width[m].mean())
    den = float(np.mean(w))
    return float(np.mean(r) / den) if den != 0 else np.nan


def upper_share(B, y, lo, hi, c, block, quarters):
    """Misses under threshold c on the days of `block` in the kept quarters: (n_above = #(y > hi + c), n_below = #(y < lo - c),
    u = n_above / (n_above + n_below), NaN if there are no misses)."""
    if quarters is None:
        return 0, 0, np.nan
    m = (B["blk"] == block) & np.isin(B["quarter"], quarters)
    y, lo, hi = np.asarray(y, float)[m], np.asarray(lo, float)[m], np.asarray(hi, float)[m]
    na, nb = int(np.sum(y > hi + c)), int(np.sum(y < lo - c))
    return na, nb, (na / (na + nb) if na + nb > 0 else np.nan)


def same_side_share(u_early, u_late):
    """Among towers with both u not NaN and != 0.5, the share whose majority side (u > 0.5) agrees in the two blocks. Returns (est, n)."""
    a, b = np.asarray(u_early, float), np.asarray(u_late, float)
    ok = ~np.isnan(a) & ~np.isnan(b) & (a != 0.5) & (b != 0.5)
    n = int(ok.sum())
    if n == 0:
        return float("nan"), 0
    return float(np.mean((a[ok] > 0.5) == (b[ok] > 0.5))), n


# ------------------------------------------------------------------ J: whole-record helpers
def coverage_c(s, c):
    return float(np.mean(np.asarray(s, float) <= c))


def q_own(s):
    return float(np.quantile(np.asarray(s, float), LEVEL, method="higher"))


def mean_raw_width(w):
    return float(np.mean(np.asarray(w, float)))


def worst_quartile_overlap(cov_a, cov_b, n_boot=ps.N_BOOT, seed=0):
    """Share of towers in the lowest quartile of cov_a (<= its 25th percentile) that are also in the lowest quartile of cov_b (0.25
    expected under independence), with a tower-bootstrap 95% percentile CI (both quartiles re-drawn inside each resample)."""
    a, b = np.asarray(cov_a, float), np.asarray(cov_b, float)

    def stat(x, y):
        wa, wb = x <= np.quantile(x, 0.25), y <= np.quantile(y, 0.25)
        return float((wa & wb).sum() / wa.sum())

    n = len(a)
    out = {"n": n, "est": stat(a, b), "lo": np.nan, "hi": np.nan, "expected": 0.25}
    if n < 8:
        return out
    idx = np.random.default_rng(seed).integers(0, n, (n_boot, n))
    bs = np.array([stat(a[i], b[i]) for i in idx])
    out["lo"], out["hi"] = (float(v) for v in np.percentile(bs, [2.5, 97.5]))
    return out
