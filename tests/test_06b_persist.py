"""Known-answer tests for stage 06b: fluxcp.persist, the fixture and the stage's refusal. Synthetic data only."""
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from fluxcp import persist as ps

ROOT = Path(__file__).resolve().parents[1]


def tower_scores(rng, bias_e, bias_l, n_years=4, per_year=140, sd=0.5):
    """Scores of one tower: early years (n_years//2) shifted by bias_e, late by bias_l; dates spread over the calendar."""
    years, months, s = [], [], []
    for k in range(n_years):
        doy = np.sort(rng.choice(365, per_year, replace=False))
        m = np.minimum(12, doy // 31 + 1)
        years += [2000 + k] * per_year
        months += list(m)
        s += list((bias_e if k < n_years // 2 else bias_l) + sd * rng.standard_normal(per_year))
    return np.array(years), np.array(months), np.array(s)


def summarise(towers):
    rows = []
    for yr, mo, s in towers:
        B = ps.make_blocks(yr, mo, s)
        rows.append(ps.tower_summary(B, 0.0, ps.keep_quarters(B)))
    return pd.DataFrame(rows)


def test_a_stable_bias_gives_high_rho():
    rng = np.random.default_rng(0)
    b = rng.normal(0, 1.0, 60)
    t = summarise([tower_scores(rng, bi, bi, sd=0.2) for bi in b])
    r = ps.spearman_boot(t.qown_early_std, t.qown_late_std, n_boot=500, seed=0)
    assert r["rho"] > 0.9 and r["lo"] > 0.8
    assert ps.reading(r["rho"], r["lo"], r["hi"]).startswith("persistence detected (strong)")


def test_b_independent_corrections_give_rho_near_zero():
    rng = np.random.default_rng(1)
    t = summarise([tower_scores(rng, rng.normal(0, 1), rng.normal(0, 1)) for _ in range(80)])
    cl = np.arange(len(t)) // 2
    r = ps.spearman_boot(t.qown_early_std, t.qown_late_std, n_boot=500, seed=0, clusters=cl)
    assert abs(r["rho"]) < 0.3
    assert r["lo"] < 0 < r["hi"] and r["clo"] < 0 < r["chi"]
    assert ps.reading(r["rho"], r["lo"], r["hi"]).startswith("inconclusive") or r["hi"] < 0.3


def test_c_eligibility_rules():
    rng = np.random.default_rng(2)
    one_year = tower_scores(rng, 0, 0, n_years=1, per_year=300)
    short = tower_scores(rng, 0, 0, n_years=4, per_year=40)      # 80 days per block
    full = tower_scores(rng, 0, 0, n_years=4, per_year=140)      # 280 per block
    t = summarise([one_year, short, full])
    assert [ps.eligible(r, 100) for _, r in t.iterrows()] == [False, False, True]
    assert [ps.eligible(r, 60) for _, r in t.iterrows()] == [False, True, True]   # 80 >= 60 and quarters have >= 15 days
    assert t.loc[0, "n_years"] == 1 and np.isnan(t.loc[0, "qown_early_std"])
    # block split: 3 years -> 1 early, 2 late
    B = ps.make_blocks([2000] * 5 + [2001] * 5 + [2002] * 5, [1] * 15, np.zeros(15))
    assert ps.block_counts(B) == (5, 10)
    # fewer than 3 quarters with >= 15 days in both blocks -> no standardised result
    yr, mo, s = tower_scores(rng, 0, 0, n_years=4, per_year=140)
    mo = np.where(mo > 6, 1 + (mo % 2), mo)   # squeeze every month into Q1/Q2
    assert ps.keep_quarters(ps.make_blocks(yr, mo, s)) is None


def test_d_quarter_standardisation():
    rng = np.random.default_rng(3)
    # identical composition: 20 days in each quarter in both blocks -> standardised == chronological
    yr, mo, s = [], [], []
    for y in (2000, 2001):
        for q in range(4):
            yr += [y] * 20
            mo += [3 * q + 1] * 20
            s += list(rng.normal(q, 1.0, 20))
    B = ps.make_blocks(yr, mo, s)
    qs = ps.keep_quarters(B)
    assert qs == [1, 2, 3, 4]
    for blk in (0, 1):
        assert abs(ps.block_coverage(B, blk, 1.0, qs) - ps.block_coverage(B, blk, 1.0)) < 1e-12
        assert ps.block_qown(B, blk, qs) == ps.block_qown(B, blk)
    # skewed composition: early block dominated by Q1 (low scores), late by Q4 (high scores)
    yr, mo, s = [], [], []
    for y, heavy in ((2000, 0), (2001, 3)):
        for q in range(4):
            n = 160 if q == heavy else 20
            yr += [y] * n
            mo += [3 * q + 1] * n
            s += list(rng.normal(q, 0.3, n))
    B = ps.make_blocks(yr, mo, s)
    qs = ps.keep_quarters(B)
    assert qs == [1, 2, 3, 4]
    for blk in (0, 1):
        assert abs(ps.block_coverage(B, blk, 1.5, qs) - ps.block_coverage(B, blk, 1.5)) > 0.1
    # weighted quantile with equal weights reproduces numpy 'higher'
    x = rng.normal(size=37)
    assert ps.weighted_quantile_higher(x, np.ones(37)) == float(np.quantile(x, 0.9, method="higher"))


def test_e_linear_assignment():
    rng = np.random.default_rng(4)
    scores = [rng.normal(m, 0.4, 120) for m in rng.normal(0, 1, 25)]
    q_own = np.array([np.quantile(s, 0.9, method="higher") for s in scores])
    # arbitrary thresholds: assignment never does worse than identity
    th = rng.normal(0, 1, 25)
    _, d_asg, d_id = ps.best_assignment(scores, th)
    assert d_asg <= d_id + 1e-12
    # multiset contains each tower's own q_own (in scrambled order): assignment reaches 0 deficit; identity does not
    perm = rng.permutation(25)
    asg, d_asg, d_id = ps.best_assignment(scores, q_own[perm])
    assert d_asg == 0.0 and d_id > 0.0
    assert np.allclose(ps.cov_by_threshold(scores, asg) >= 0.9, True)


def test_a2b_runs_and_own_beats_global_when_stable():
    rng = np.random.default_rng(5)
    n = 50
    b = rng.normal(0, 1, n)
    qe, ql = b + 0.05 * rng.standard_normal(n), b + 0.05 * rng.standard_normal(n)
    xy = rng.uniform(0, 10, (n, 2))
    D = np.sqrt(((xy[:, None] - xy[None]) ** 2).sum(-1))
    rows, pairs = ps.a2b_scores(ql, ps.a2b_predictors(qe, D, D), n_boot=300)
    mae = {r["predictor"]: r["mae"] for r in rows}
    assert mae["own"] < mae["global_median"]
    d = [p for p in pairs if p["a"] == "own" and p["b"] == "global_median" and p["stat"] == "mae"][0]
    assert d["diff"] < 0 and d["hi"] < 0


def test_fixture_dry_run_and_refusal(tmp_path):
    env = {**{k: v for k, v in os.environ.items() if not k.startswith("FC_")}, "FC_DRY": "1", "FC_ROOT": str(tmp_path), "FC_N_BOOT": "60", "FC_ONLY_CELLS": "spatial_GPP", "PYTHONPATH": str(ROOT / "src")}
    r = subprocess.run([sys.executable, str(ROOT / "stages/06b_persist.py")], env=env, capture_output=True, text=True, timeout=50)
    assert r.returncode == 0, r.stdout + r.stderr
    out = tmp_path / "runs/stage06_dry/spatial_GPP"
    for f in ps_files():
        assert (out / f).exists()
    p = pd.read_csv(out / "a2_persistence.csv")
    assert {"rho_qown", "rho_cov"} <= set(p.stat)
    r2 = subprocess.run([sys.executable, str(ROOT / "stages/06b_persist.py")], env=env, capture_output=True, text=True, timeout=50)
    assert r2.returncode != 0 and "refusing to overwrite" in (r2.stdout + r2.stderr)
    r3 = subprocess.run([sys.executable, str(ROOT / "stages/06b_read.py"), str(tmp_path / "runs/stage06_dry")], env=env, capture_output=True, text=True, timeout=50)
    assert r3.returncode == 0 and "A4 magnitude" in r3.stdout


def ps_files():
    return ["a2_blocks_towers.csv", "a2_persistence.csv", "a2b_prediction.csv", "a4_targeting.csv", "manifest_06b.json"]
