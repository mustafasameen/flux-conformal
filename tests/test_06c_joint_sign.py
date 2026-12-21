"""Known-answer tests for stage 06c: fluxcp.joint_sign and the stage's refusal / DRY run. Synthetic data only."""
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from fluxcp import joint_sign as js
from fluxcp import persist as ps

ROOT = Path(__file__).resolve().parents[1]


def tower(rng, bias_e, bias_l, n_years=4, per_year=140, sd=0.3, width=2.0):
    """One tower: resid = y - q50 shifted by bias_e in the early years, bias_l in the late years; interval q50 +- width/2."""
    years, months, res = [], [], []
    for k in range(n_years):
        doy = np.sort(rng.choice(365, per_year, replace=False))
        years += [2000 + k] * per_year
        months += list(np.minimum(12, doy // 31 + 1))
        res += list((bias_e if k < n_years // 2 else bias_l) + sd * rng.standard_normal(per_year))
    years, months, res = np.array(years), np.array(months), np.array(res)
    lo, hi = np.full(len(res), -width / 2), np.full(len(res), width / 2)
    s = np.maximum(lo - res, res - hi)
    return years, months, res, lo, hi, s


def sign_stats(towers, c=0.0):
    rows = []
    for yr, mo, res, lo, hi, s in towers:
        B = ps.make_blocks(yr, mo, s)
        q = ps.keep_quarters(B)
        w = hi - lo
        r = {"b_e": js.rel_bias(B, res, w, 0, q), "b_l": js.rel_bias(B, res, w, 1, q)}
        for blk, n in ((0, "e"), (1, "l")):
            r[f"na_{n}"], r[f"nb_{n}"], r[f"u_{n}"] = js.upper_share(B, res, lo, hi, c, blk, q)
        rows.append(r)
    return pd.DataFrame(rows)


def test_a_persistent_bias_gives_high_s1():
    rng = np.random.default_rng(0)
    b = rng.normal(0, 0.8, 60)
    t = sign_stats([tower(rng, bi, bi) for bi in b])
    r = ps.spearman_boot(t.b_e, t.b_l, n_boot=500, seed=0)
    assert r["rho"] > 0.8 and r["lo"] > 0.5


def test_b_independent_bias_ci_covers_zero():
    rng = np.random.default_rng(1)
    t = sign_stats([tower(rng, rng.normal(0, 0.8), rng.normal(0, 0.8)) for _ in range(80)])
    r = ps.spearman_boot(t.b_e, t.b_l, n_boot=500, seed=0)
    assert r["lo"] < 0 < r["hi"]


def test_c_joint_gpp_et_site_effect():
    rng = np.random.default_rng(2)
    n = 120
    shared = rng.normal(0, 1, n)

    def cov(site_eff):
        return np.array([js.coverage_c(0.8 * e + 0.5 * rng.standard_normal(300), 0.0) for e in site_eff])

    r = ps.spearman_boot(cov(shared), cov(shared), n_boot=500, seed=0)
    assert r["rho"] > 0.7 and r["lo"] > 0.5
    r0 = ps.spearman_boot(cov(rng.normal(0, 1, n)), cov(rng.normal(0, 1, n)), n_boot=500, seed=0)
    assert r0["lo"] < 0 < r0["hi"]


def test_d_always_above_gives_u_one_and_same_side_one():
    rng = np.random.default_rng(3)
    towers = [tower(rng, 3.0, 3.0, sd=0.2) for _ in range(12)]   # resid ~ +3 vs half-width 1: every miss is above
    t = sign_stats(towers)
    assert (t.u_e == 1.0).all() and (t.u_l == 1.0).all() and (t.nb_e == 0).all()
    est, n = js.same_side_share(t.u_e, t.u_l)
    assert est == 1.0 and n == 12
    # u == 0.5 and NaN are excluded
    assert js.same_side_share([1.0, 0.5, np.nan, 0.0], [1.0, 1.0, 1.0, 1.0]) == (0.5, 2)
    # a tower that misses on both sides in equal numbers is u = 0.5
    B = ps.make_blocks([2000, 2000, 2001, 2001], [1, 1, 1, 1], np.zeros(4))
    assert js.upper_share(B, [5.0, -5.0, 5.0, -5.0], [-1.0] * 4, [1.0] * 4, 0.0, 0, [1])[2] == 0.5
    assert np.isnan(js.upper_share(B, [0.0] * 4, [-1.0] * 4, [1.0] * 4, 0.0, 0, [1])[2])


def test_e_worst_quartile_overlap():
    rng = np.random.default_rng(4)
    x = rng.normal(size=200)
    assert js.worst_quartile_overlap(x, x, n_boot=200, seed=0)["est"] == 1.0
    r = js.worst_quartile_overlap(x, rng.normal(size=200), n_boot=500, seed=0)
    assert 0.1 < r["est"] < 0.4 and r["lo"] < 0.25 < r["hi"]


def test_rel_bias_standardises_and_handles_none():
    B = ps.make_blocks([2000] * 4 + [2001] * 4, [1, 1, 4, 4, 1, 1, 4, 4], np.zeros(8))
    resid = np.array([1.0, 1.0, 3.0, 3.0, 0, 0, 0, 0])
    width = np.array([2.0, 2.0, 2.0, 2.0, 1, 1, 1, 1])
    assert abs(js.rel_bias(B, resid, width, 0, [1]) - 0.5) < 1e-12
    assert abs(js.rel_bias(B, resid, width, 0, [1, 2]) - 1.0) < 1e-12
    assert np.isnan(js.rel_bias(B, resid, width, 0, None))


def _env(tmp_path, **extra):
    base = {k: v for k, v in os.environ.items() if not k.startswith("FC_")}
    return {**base, "FC_DRY": "1", "FC_ROOT": str(tmp_path), "FC_N_BOOT": "100", "PYTHONPATH": str(ROOT / "src"), **extra}


def test_f_refuses_overwrite_and_g_dry_end_to_end(tmp_path):
    env = _env(tmp_path)
    cmd = [sys.executable, str(ROOT / "stages/06c_joint_sign.py")]
    r = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stdout + r.stderr
    out = tmp_path / "runs/stage06c_dry"
    for c in ("spatial_GPP", "spatial_ET", "TA40_GPP", "TA40_ET"):
        for f in ("s_towers.csv", "s_stats.csv"):
            assert (out / c / f).exists()
    for sp in ("spatial", "TA40"):
        for f in ("j_towers.csv", "j_stats.csv"):
            assert (out / f"{sp}_joint" / f).exists()
    assert (out / "manifest_06c.json").exists()
    j = pd.read_csv(out / "spatial_joint/j_stats.csv")
    assert {"J1_cov_rho", "J1b_relq_rho", "J3_worst_quartile_overlap"} <= set(j.stat)
    assert float(j[j.stat == "J1_cov_rho"].est.iloc[0]) > 0.3     # planted shared site effect
    s = pd.read_csv(out / "spatial_GPP/s_stats.csv")
    assert float(s[(s.stat == "S1_relbias_rho") & (s.min_days == 100)].est.iloc[0]) > 0.5   # planted persistent bias
    r2 = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=300)
    assert r2.returncode != 0 and "refusing to overwrite" in (r2.stdout + r2.stderr)
    r3 = subprocess.run(cmd, env=_env(tmp_path, FC_FORCE="1"), capture_output=True, text=True, timeout=300)
    assert r3.returncode == 0, r3.stdout + r3.stderr
