import numpy as np
import pandas as pd

from fluxcp.metrics import (
    interval_score, paired_site_bootstrap, per_site_table, site_bootstrap, summarize,
)


def _df():
    # site A: y=[1,2,3], interval [0,2.5] -> covers 2/3, width 2.5, mean|y|=2
    # site B: y=[0,0], interval [-1,1] -> covers 2/2, width 2, mean|y|=0 -> rel NaN
    return pd.DataFrame({
        "s": ["A", "A", "A", "B", "B"], "y": [1, 2, 3, 0, 0],
        "lo": [0, 0, 0, -1, -1], "hi": [2.5, 2.5, 2.5, 1, 1],
    })


def test_per_site_and_summary():
    t = per_site_table(_df(), "s", "y", "lo", "hi")
    a, b = t.iloc[0], t.iloc[1]
    assert (a.site_id, a.n_days) == ("A", 3)
    assert np.isclose(a.coverage, 2 / 3) and a.mean_width == 2.5
    assert a.mean_abs_y == 2.0 and np.isclose(a.rel_width, 1.25)
    assert b.coverage == 1.0 and b.mean_width == 2.0 and np.isnan(b.rel_width)
    s = summarize(t, thresh=0.8)
    assert np.isclose(s["site_weighted_coverage"], (2 / 3 + 1) / 2)
    assert np.isclose(s["day_pooled_coverage"], 4 / 5)
    assert np.isclose(s["p10_site_coverage"], 2 / 3 + 0.1 * (1 / 3))
    assert s["share_sites_below"] == 0.5
    assert np.isclose(s["mean_width"], 2.25)
    assert np.isclose(s["mean_rel_width"], 1.25)
    assert s["n_sites"] == 2


def test_bootstraps():
    t = pd.DataFrame({"site_id": range(10), "coverage": 0.9})
    f = lambda d: d["coverage"].mean()
    est, lo, hi = site_bootstrap(t, f, n_boot=200)
    assert lo == hi == est
    d, lo, hi = paired_site_bootstrap(t, t, "coverage", n_boot=200)
    assert d == lo == hi == 0.0
    t2 = pd.DataFrame({"site_id": range(10), "coverage": np.arange(10) / 10})
    est, lo, hi = site_bootstrap(t2, f, n_boot=2000)
    assert lo < est < hi
    d, lo, hi = paired_site_bootstrap(t2, t2.assign(coverage=t2.coverage + 0.1), "coverage")
    assert np.isclose(d, 0.1) and np.isclose(lo, 0.1) and np.isclose(hi, 0.1)


def test_interval_score():
    # y inside: width 2; y=3 above hi=1: 2 + 2/0.1*2 = 42; y=-1 below lo=0,hi=2: 2+20
    sc = interval_score([1.0, 3.0, -1.0], [0, 0, 0], [2, 1, 2], 0.1)
    assert np.isclose(sc, (2 + (1 + 40) + (2 + 20)) / 3)
