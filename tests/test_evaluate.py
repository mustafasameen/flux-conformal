import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from fluxcp import evaluate as ev  # noqa: E402
from fluxcp import metrics as mt  # noqa: E402

PRED = ["xgb_mean", "lgb_q05", "lgb_q95", "qrf_q05", "qrf_q50", "qrf_q95"]


def _frame(rng, specs, prefix, igbps=("ENF", "GRA")):
    """specs: list of (n_days, noise_sd, site_offset_sd). Prediction = truth mean; site offset unseen by the model."""
    parts = []
    for i, (n, sd, osd) in enumerate(specs):
        mu = rng.normal(size=n) * 2
        y = mu + rng.normal() * osd + sd * rng.normal(size=n)
        d = pd.DataFrame({"site_id": f"{prefix}{i:03d}", "date": pd.date_range("2019-01-01", periods=n),
                          "y": y, "igbp": igbps[i % len(igbps)], "xgb_mean": mu})
        d["lgb_q05"], d["lgb_q95"] = mu - 1.645 * sd, mu + 1.645 * sd
        d["qrf_q05"], d["qrf_q95"], d["qrf_q50"] = mu - 1.2 * sd, mu + 1.2 * sd, mu
        parts.append(d)
    return pd.concat(parts, ignore_index=True)


def _site_cov(df, arm):
    return mt.per_site_table(df, "site_id", "y", f"lo_{arm}", f"hi_{arm}")["coverage"].mean()


def test_a_exchangeable_a4_coverage():
    covs = []
    for seed in range(20):
        rng = np.random.default_rng(seed)

        def draw(n):
            return [(80, float(np.exp(rng.normal(0, 0.5))), 0.7) for _ in range(n)]
        calib, test = _frame(rng, draw(60), "c"), _frame(rng, draw(40), "t")
        iv, _ = ev.build_arms(calib, test)
        covs.append(_site_cov(iv, "A4"))
    m = float(np.mean(covs))
    print("test (a) mean A4 coverage", m)
    assert 0.87 <= m <= 0.93


def test_b_pooled_undercovers_hard_small_sites():
    rng = np.random.default_rng(1)
    spec = [(400, 0.3, 0.0)] * 10 + [(20, 2.0, 0.0)] * 30
    calib, test = _frame(rng, spec, "c"), _frame(rng, spec, "t")
    iv, info = ev.build_arms(calib, test)
    c3, c4 = _site_cov(iv, "A3"), _site_cov(iv, "A4")
    assert c3 < c4 - 0.05, (c3, c4)
    assert info["q"]["A3"] < info["q"]["A4"]


def test_c_a0_hand_computed_and_fallbacks():
    y_a1 = np.arange(1, 41, dtype=float)       # ENF month 1: 40 rows -> cell used
    y_a2 = np.arange(100, 110, dtype=float)    # ENF month 2: 10 rows -> igbp fallback
    y_g = np.array([5.0, 6.0])                 # GRA only 2 rows
    calib = pd.concat([
        pd.DataFrame({"igbp": "ENF", "month": 1, "y": y_a1}),
        pd.DataFrame({"igbp": "ENF", "month": 2, "y": y_a2}),
        pd.DataFrame({"igbp": "GRA", "month": 1, "y": y_g})], ignore_index=True)
    test = pd.DataFrame({"igbp": ["ENF", "ENF", "XXX"], "month": [1, 2, 1]})
    lo, hi, fb = ev.a0_intervals(calib, test)
    assert np.allclose([lo[0], hi[0]], np.quantile(y_a1, [0.05, 0.95]))
    both = np.r_[y_a1, y_a2]
    assert np.allclose([lo[1], hi[1]], np.quantile(both, [0.05, 0.95]))
    assert np.allclose([lo[2], hi[2]], np.quantile(calib["y"], [0.05, 0.95]))
    assert (fb["n_test_rows_cell"], fb["n_test_rows_igbp_fallback"], fb["n_test_rows_global_fallback"]) == (1, 1, 1)
    assert abs(lo[0] - 2.95) < 1e-9 and abs(hi[0] - 38.05) < 1e-9


def _summ(over=None, base=None):
    """Planted summary. over: {(arm, metric): value}."""
    base = base or {}
    rows = []
    for a in ev.ARMS:
        d = dict(site_weighted_coverage=0.90, p10_site_coverage=0.80, share_sites_below=0.05, mean_width=8.0,
                 mean_rel_width=1.0, interval_score=20.0, day_pooled_coverage=0.9)
        if a == "A0":
            d.update(mean_width=10.0, site_weighted_coverage=0.90)
        if a in ("A1", "A2"):
            d.update(site_weighted_coverage=0.80, mean_width=5.0)
        if a in ("A5", "A9"):
            d.update(mean_width=6.0)
        d.update({m: v for (aa, m), v in base.items() if aa == a})
        d.update({m: v for (aa, m), v in (over or {}).items() if aa == a})
        rows += [(a, m, v, np.nan, np.nan) for m, v in d.items()]
    return pd.DataFrame(rows, columns=["arm", "metric", "estimate", "ci_lo", "ci_hi"])


def _contr(wd=-2.0, wlo=-3.0, whi=-1.0, cd=0.0):
    rows = []
    for a, b in ev.CONTRAST_PAIRS:
        for col in ev.CONTRAST_COLS:
            if (a, b) in (("A4", "A5"), ("A4", "A9")) and col == "mean_width":
                rows.append((a, b, col, wd, wlo, whi))
            elif (a, b) in (("A4", "A5"), ("A4", "A9")) and col == "coverage":
                rows.append((a, b, col, cd, -0.02, 0.02))
            else:
                rows.append((a, b, col, 0.0, -1.0, 1.0))
    return pd.DataFrame(rows, columns=["first", "second", "column", "delta", "ci_lo", "ci_hi"])


def test_d_red_line():
    bad = ev.red_line(_summ({("A3", "mean_width"): 11.0, ("A3", "site_weighted_coverage"): 0.85}))
    assert [b[0] for b in bad] == ["A3"]
    assert ev.red_line(_summ({("A3", "mean_width"): 7.0, ("A3", "site_weighted_coverage"): 0.85})) == []
    # wider but higher coverage is a trade-off, not a defect
    assert ev.red_line(_summ({("A3", "mean_width"): 11.0, ("A3", "site_weighted_coverage"): 0.95})) == []
    # equal width and equal coverage is flagged (>= and <=)
    assert [b[0] for b in ev.red_line(_summ({("A4", "mean_width"): 10.0}))] == ["A4"]


def _write_cells(out, summaries, dry=False, cells=None):
    for (sc, tg), (s, c) in summaries.items():
        if cells and (sc, tg) not in cells:
            continue
        d = out / f"{sc}_{tg}"
        d.mkdir(parents=True)
        s.to_csv(d / "summary.csv", index=False)
        c.to_csv(d / "contrasts.csv", index=False)
        (d / "manifest.json").write_text(json.dumps({"dry": dry, "fake_quantile_models": False,
                                                     "input_preds_sha256": "abc123", "finished_utc": "x"}))


def _planted(ta_over=None, spatial_over=None, contr=None):
    sp = _summ(spatial_over or {("A4", "p10_site_coverage"): 0.6, ("A4", "share_sites_below"): 0.05})
    ta = _summ(ta_over or {("A4", "site_weighted_coverage"): 0.84, ("A4", "share_sites_below"): 0.30})
    c = contr if contr is not None else _contr()
    return {("spatial", "GPP"): (sp, c), ("spatial", "ET"): (sp, c), ("TA40", "GPP"): (ta, c), ("TA40", "ET"): (ta, c)}


def _read(out, **env):
    e = {**os.environ, "FC_OUT_ROOT": str(out)}
    e.pop("FC_ALLOW_DRY", None)
    e.pop("FC_READ_SCENARIO", None)
    e.update(env)
    return subprocess.run([sys.executable, str(ROOT / "stages/03_read.py")], env=e, capture_output=True, text=True)


def _verdicts(stdout):
    return {ln.split()[0]: ln.split()[1] for ln in stdout.splitlines() if ln[:2] in ("P1", "P2", "P3", "P4", "P5")}


def test_e_reader_known_answers(tmp_path):
    out = tmp_path / "ok"
    _write_cells(out, _planted())
    r = _read(out)
    assert r.returncode == 0, r.stderr
    assert "PROVENANCE" in r.stdout and "abc123" in r.stdout
    assert _verdicts(r.stdout) == {p: "HOLDS" for p in ("P1", "P2", "P3", "P4", "P5")}
    assert "RED_LINE OK" in r.stdout

    # flip each: P1 (A5 spatial 0.95), P2 (A1 0.86 in TA40), P3 (TA40 share not higher), P4 (p10 0.8), P5 (CI crosses 0)
    out = tmp_path / "flip"
    pl = _planted(spatial_over={("A4", "p10_site_coverage"): 0.8, ("A5", "site_weighted_coverage"): 0.95,
                                ("A4", "share_sites_below"): 0.05},
                  ta_over={("A4", "site_weighted_coverage"): 0.84, ("A4", "share_sites_below"): 0.02,
                           ("A1", "site_weighted_coverage"): 0.86},
                  contr=_contr(whi=0.5))
    _write_cells(out, pl)
    r = _read(out)
    assert _verdicts(r.stdout) == {p: "FAILS" for p in ("P1", "P2", "P3", "P4", "P5")}, r.stdout
    # P3 needs the share condition for the same arm: cov<0.87 AND higher share
    out = tmp_path / "p5cov"
    _write_cells(out, _planted(contr=_contr(cd=-0.02)))
    assert _verdicts(_read(out).stdout)["P5"] == "FAILS"


def test_e_reader_spatial_never_opens_ta40(tmp_path):
    out = tmp_path / "sp"
    _write_cells(out, _planted(), cells=[("spatial", "GPP"), ("spatial", "ET")])
    assert not (out / "TA40_GPP").exists()
    r = _read(out, FC_READ_SCENARIO="spatial")
    assert r.returncode == 0, r.stderr
    v = _verdicts(r.stdout)
    assert v["P1"] == v["P2"] == v["P4"] == v["P5"] == "HOLDS" and v["P3"] == "NOT"
    assert "TA40" not in "".join(l for l in r.stdout.splitlines() if l.startswith("PROVENANCE"))
    assert _read(out).returncode != 0  # all-scenario read needs the TA40 files


def test_f_refusals_and_end_to_end(tmp_path):
    out = tmp_path / "dryread"
    _write_cells(out, _planted(), dry=True)
    r = _read(out)
    assert r.returncode != 0 and "REFUSE" in (r.stderr + r.stdout)
    assert _read(out, FC_ALLOW_DRY="1").returncode == 0

    # stage 03 end to end on a synthetic preds.parquet
    rng = np.random.default_rng(3)
    calib = _frame(rng, [(60, 1.0, 0.5)] * 15, "c")
    test = _frame(rng, [(60, 1.0, 0.5)] * 6, "t")
    test.loc[test.site_id == "t000", "site_id"] = "US-SP1"
    calib["role"], test["role"] = "calib", "test"
    preds = pd.concat([calib, test], ignore_index=True).drop(columns="igbp")
    preds["fit"] = "x"
    preds["date"] = pd.to_datetime(preds["date"])
    preds = preds[["site_id", "date", "y", "role", "fit"] + PRED]
    sites = pd.concat([calib, test])[["site_id", "igbp"]].drop_duplicates()
    daily, ind = tmp_path / "daily", tmp_path / "in" / "TA40_GPP"
    daily.mkdir(); ind.mkdir(parents=True)
    sites.to_csv(daily / "sites.csv", index=False)
    preds.to_parquet(ind / "preds.parquet", index=False)

    def run(dry, allow):
        (ind / "manifest.json").write_text(json.dumps({"dry": dry, "fake_quantile_models": False}))
        env = {**os.environ, "FC_DAILY": str(daily), "FC_IN_ROOT": str(tmp_path / "in"),
               "FC_OUT_ROOT": str(tmp_path / "out"), "FC_TASK": "2", "FC_N_BOOT": "100"}
        env.pop("FC_ALLOW_DRY", None)
        if allow:
            env["FC_ALLOW_DRY"] = "1"
        return subprocess.run([sys.executable, str(ROOT / "stages/03_coverage.py")], env=env, capture_output=True,
                              text=True)
    r = run(True, False)
    assert r.returncode != 0 and "REFUSE" in (r.stderr + r.stdout)
    assert not (tmp_path / "out").exists()
    r = run(False, False)
    assert r.returncode == 0, r.stderr
    o = tmp_path / "out" / "TA40_GPP"
    for f in ["intervals.parquet", "per_site.csv", "summary.csv", "contrasts.csv", "florida.csv", "calib.json",
              "manifest.json"]:
        assert (o / f).exists(), f
    assert sum(l.startswith("ARM TA40 GPP") for l in r.stdout.splitlines()) == 8
    iv = pd.read_parquet(o / "intervals.parquet")
    assert len(iv) == len(test) and {"lo_A0", "hi_A9", "lo_A6"} <= set(iv.columns)
    s = pd.read_csv(o / "summary.csv")
    assert set(s.metric) == {"site_weighted_coverage", "p10_site_coverage", "share_sites_below", "mean_width",
                             "mean_rel_width", "interval_score", "day_pooled_coverage"}
    c = pd.read_csv(o / "contrasts.csv")
    assert len(c) == 13 * 3
    assert pd.read_csv(o / "florida.csv")["site_id"].unique().tolist() == ["US-SP1"]
    m = json.loads((o / "manifest.json").read_text())
    assert m["n_calib_sites"] == 15 and m["n_test_sites"] == 6 and m["dry"] is False and len(m["input_preds_sha256"]) == 64
    assert json.loads((o / "calib.json").read_text())["q"]["A4"] > 0
    # dry allowed: flags propagate, goes through
    r = run(True, True)
    assert r.returncode == 0 and json.loads((o / "manifest.json").read_text())["dry"] is True
