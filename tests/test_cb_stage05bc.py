"""Unit tests for stages 05b/05c: fluxcp.cbmodel, fluxcp.cbtest, the K6 refusal, the reader. Synthetic data only."""
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fluxcp import carbonbench as cb
from fluxcp import cbmodel as cm
from fluxcp import cbtest as T
from fluxcp import conformal as cf
from fluxcp import controls as ct
from fluxcp import locality as lc
from fluxcp import models

ROOT = Path(__file__).resolve().parents[1]
QC = cb.QC_COL
POOL = np.array([32, 100, 250, 447, 870, 1879, 4080])


# ------------------------------------------------------------------ helpers
def raw_targets():
    n = 8
    return pd.DataFrame({
        "TIMESTAMP": [20000101, 20000224, 20000225, 20000226, 20000227, 20000228, 20000229, 20000301],
        "GPP_NT_VUT_USTAR50": [1.0, 1.5, 1.0, -9999, 1.0, 1.0, 1.0, 1.0],
        "RECO_NT_VUT_USTAR50": [2.0] * n, "NEE_VUT_USTAR50": [3.0, 3.5, 3.0, 3.0, 3.0, -9999, 3.0, 3.0],
        QC: [1.0, 1.0, 1.0, 1.0, 0.5, 1.0, 1.0, 1.0],
        "site": ["A"] * 7 + ["B"], "lat": [10.12345] * n, "lon": [20.98765] * n, "IGBP": ["ENF"] * n, "network": ["FLX"] * n})


def feature_frames(targets):
    m = targets[["date", "site"]].copy()
    for i, c in enumerate(cb.MODIS_COLS):
        m[c] = np.arange(len(m)) + 10.0 * i
    e = targets[["date", "site"]].copy()
    for i, c in enumerate(cb.ERA5_MINIMAL):
        e[c] = np.arange(len(e)) + 100.0 * i
    return m, e


def synth_sites_folds(n_cal=12, n_test=3, n_excl=2):
    rows = [(f"C{i:02d}", "calibration") for i in range(n_cal)] + [(f"T{i:02d}", "test") for i in range(n_test)] + \
           [(f"X{i:02d}", "excluded") for i in range(n_excl)] + [("L00", "ineligible")]
    sites = pd.DataFrame(rows, columns=["site", "role"])
    folds = pd.DataFrame({"site": [f"C{i:02d}" for i in range(n_cal)], "fold": [i % 10 for i in range(n_cal)]})
    return sites, folds


def synth_rows(sites, days=40, seed=0):
    rng = np.random.default_rng(seed)
    parts = []
    for s, role in zip(sites["site"], sites["role"]):
        n = days
        d = pd.DataFrame(rng.normal(0, 1, (n, len(cb.PREDICTORS))), columns=list(cb.PREDICTORS))
        d.insert(0, "date", pd.date_range("2001-01-01", periods=n))
        d.insert(1, "site", s)
        d.insert(2, "IGBP", ["ENF", "GRA"][sum(map(ord, s)) % 2])
        d["month"] = d["date"].dt.month
        d["QC"] = np.tile([1.0, 1.0, 0.5, 0.25], n // 4 + 1)[:n]
        g = 3 + 2 * d["temperature_2m"] + 0.5 * d["leaf_area_index_high_vegetation"] + rng.normal(0, 0.3, n)
        d["GPP_NT_VUT_USTAR50"], d["RECO_NT_VUT_USTAR50"], d["NEE_VUT_USTAR50"] = g, 0.5 * g, -0.5 * g
        parts.append(d)
    return pd.concat(parts, ignore_index=True)[cm.ROW_COLS]


@pytest.fixture(scope="module")
def syn():
    calib, test, sites, V = T.make_synthetic(180, 24, POOL, seed=3, corr=1.0, max_days=60)
    return calib, test, sites, V


# ------------------------------------------------------------------ rows, features, task map
def test_task_map():
    assert cm.task_map(0) == ("GPP", "0") and cm.task_map(9) == ("GPP", "9") and cm.task_map(10) == ("GPP", "full")
    assert cm.task_map(11) == ("RECO", "0") and cm.task_map(32) == ("NEE", "full")
    with pytest.raises(ValueError):
        cm.task_map(33)


def test_targets_with_flux_same_rows_as_official():
    t = raw_targets()
    koppen, ks = {"A": "C", "B": "D"}, {"A": "Cfb", "B": "Dfc"}
    mine = cm.targets_with_flux(t.copy(), koppen, ks)
    off, _ = cb._targets_official_frame(t.copy(), koppen, ks)
    assert list(zip(mine["date"], mine["site"])) == list(zip(off["date"], off["site"]))     # same rows, same order
    assert len(mine) == 5                                                                # dates, -9999 GPP and -9999 NEE rows dropped
    assert set(cb.CB_FLUX_COLS) <= set(mine.columns) and (mine["QC"] == off[QC]).all()
    assert mine.loc[mine["date"] == pd.Timestamp("2000-02-24"), "GPP_NT_VUT_USTAR50"].iloc[0] == 1.5
    # a site without Koppen is dropped exactly as in the official loader
    assert set(cm.targets_with_flux(t.copy(), {"A": "C"}, {"A": "Cfb"})["site"]) == {"A"}


def test_rows_from_frames_complete_only_and_columns():
    t = cm.targets_with_flux(raw_targets(), {"A": "C", "B": "D"}, {"A": "Cfb", "B": "Dfc"})
    m, e = feature_frames(t)
    m.loc[0, "clouds"] = np.nan                 # the first day is no longer complete
    rows, cnt = cm.rows_from_frames(t, m, e)
    assert list(rows.columns) == cm.ROW_COLS and len(rows) == len(t) - 1
    assert cnt["complete_rows"] == len(rows) and rows["month"].between(1, 12).all()
    assert set(cm.TARGETS.values()) <= set(rows.columns)


def test_igbp_onehot_fixed_order_and_unknown():
    assert cm.OFFICIAL_IGBP == ["CRO", "CSH", "CVM", "DBF", "DNF", "EBF", "ENF", "GRA", "MF", "OSH", "SAV", "SNO", "URB", "WAT", "WET", "WSA"]
    rows = synth_rows(synth_sites_folds()[0].iloc[:3]).iloc[:6].copy()
    rows["IGBP"] = ["CRO", "WSA", "ENF", "ZZZ", "GRA", "DBF"]
    X, names, n_unk = cm.feature_matrix(rows)
    assert X.shape == (6, 18 + 16) and names == list(cb.PREDICTORS) + [f"IGBP_{c}" for c in cm.OFFICIAL_IGBP]
    oh = X[:, 18:]
    assert oh[0, 0] == 1 and oh[1, 15] == 1 and oh[2, 6] == 1 and oh[4, 7] == 1 and oh[5, 3] == 1
    assert oh[3].sum() == 0 and n_unk == 1 and (oh.sum(1)[[0, 1, 2, 4, 5]] == 1).all()
    assert not any(c in names for c in ("lat", "lon", "Koppen", "tower_lat", "tower_lon")) and X.dtype == np.float32


# ------------------------------------------------------------------ fit plan, leakage, fit_one
def test_build_plan_roles_and_leakage():
    sites, folds = synth_sites_folds()
    plan = cm.build_plan(sites, folds)
    assert [p["fit"] for p in plan] == [str(i) for i in range(10)] + ["full"]
    cal = set(sites.loc[sites["role"] == "calibration", "site"])
    for p in plan[:10]:
        f = int(p["fit"])
        assert set(p["pred_sites"]) == {s for s, fo in zip(folds["site"], folds["fold"]) if fo == f}
        assert set(p["train_sites"]) == cal - set(p["pred_sites"]) and set(p["pred_role"].values()) == {"calib"}
    full = plan[-1]
    assert set(full["train_sites"]) == cal and set(full["pred_sites"]) == {"T00", "T01", "T02", "X00", "X01"}
    assert full["pred_role"]["T01"] == "test" and full["pred_role"]["X00"] == "excluded"
    bad = [dict(p) for p in plan]
    bad[3]["train_sites"] = bad[3]["train_sites"] + ["T00"]                       # a test tower in training
    with pytest.raises(AssertionError, match="non-calibration"):
        cm.check_plan(bad, sites)
    bad = [dict(p) for p in plan]
    bad[2]["train_sites"] = bad[2]["train_sites"] + bad[2]["pred_sites"][:1]     # the predicted tower in its own fit's training set
    with pytest.raises(AssertionError, match="predicted towers in training"):
        cm.check_plan(bad, sites)
    with pytest.raises(ValueError):
        cm.build_plan(sites, folds.iloc[:-1])


def test_fit_one_rows_columns_and_climatology(monkeypatch):
    monkeypatch.setenv("FC_FAKE_QUANTILE_MODELS", "1")
    sites, folds = synth_sites_folds()
    rows = synth_rows(sites)
    cfg = models.load_config(ROOT / "configs" / "stage02.yaml")
    X, _, _ = cm.feature_matrix(rows)
    plan = {p["fit"]: p for p in cm.build_plan(sites, folds)}
    out, meta = cm.fit_one(rows, X, plan["3"], "GPP", cfg, 5, 1)
    assert list(out.columns) == cm.PRED_OUT_COLS
    assert (out["QC"] == 1.0).all() and set(out["role"]) == {"calib"} and set(out["fit"]) == {"3"}
    assert set(out["site"]) == set(plan["3"]["pred_sites"]) and not set(out["site"]) & set(plan["3"]["train_sites"])
    tr = rows[rows["site"].isin(plan["3"]["train_sites"]) & (rows["QC"] >= 0.5)]
    assert meta["n_train_rows"] == len(tr) and meta["n_pred_rows"] == len(out) and meta["n_train_sites"] == len(plan["3"]["train_sites"])
    # climatology: IGBP x month mean of the target over the fit's training rows, fallback the training mean
    g = tr.groupby(["IGBP", "month"])["GPP_NT_VUT_USTAR50"].mean()
    want = [g.get((i, m), tr["GPP_NT_VUT_USTAR50"].mean()) for i, m in zip(out["IGBP"], out["month"])]
    assert np.allclose(out["clim"], want)
    assert out[["qrf_q05", "qrf_q50", "qrf_q95"]].notna().all().all() and (out["qrf_q05"] <= out["qrf_q95"]).mean() > 0.9
    full, meta_f = cm.fit_one(rows, X, plan["full"], "GPP", cfg, 5, 1)
    assert set(full["role"]) == {"test", "excluded"} and meta_f["n_train_sites"] == 12
    assert not set(full["site"]) & set(plan["full"]["train_sites"])
    # a leak planted in the plan is caught on the rows actually used
    leak = dict(plan["3"])
    leak["train_sites"] = leak["train_sites"] + leak["pred_sites"]
    with pytest.raises(AssertionError):
        cm.fit_one(rows, X, leak, "GPP", cfg, 5, 1)


def test_fit_config_and_qrf_settings():
    cfg = models.load_config(ROOT / "configs" / "stage02.yaml")
    assert cfg["qrf"] == {"n_estimators": 300, "min_samples_leaf": 10, "max_features": 0.33, "random_state": 0}
    assert cfg["quantiles"]["qrf"] == [0.05, 0.5, 0.95]
    fc = cm.fit_config(cfg, "GPP", "full", 300)
    assert fc["qrf"]["n_estimators"] == 300 and fc["train_qc_min"] == 0.5 and fc["pred_qc"] == 1.0
    assert cm.fit_config(cfg, "GPP", "0", 20)["qrf"]["n_estimators"] == 20


# ------------------------------------------------------------------ K6
def write_audit(d, tamper=False):
    sites, folds = synth_sites_folds()
    d.mkdir(parents=True, exist_ok=True)
    sites.to_csv(d / "sites.csv", index=False)
    folds.to_csv(d / "folds.csv", index=False)
    (d / "vectors.csv").write_text("site,z_a\nC00,1.0\n")
    cal = sites.loc[sites["role"] == "calibration", "site"].tolist()
    tst = sites.loc[sites["role"] == "test", "site"].tolist()
    k = cb.k_rule(len(cal))
    import hashlib
    k6 = {"calibration_list_md5": cm.md5_ids(cal), "test_list_md5": cm.md5_ids(tst), "folds_md5": cb.file_md5(d / "folds.csv"),
          "vectors_md5": cb.file_md5(d / "vectors.csv"), "k": k, "k_md5": hashlib.md5(str(k).encode()).hexdigest(),
          "K_cal": len(cal), "n_test": len(tst)}
    (d / "manifest.json").write_text(json.dumps({"K6": k6}))
    if tamper:
        (d / "folds.csv").write_text((d / "folds.csv").read_text() + "C99,0\n")
    return k6


def test_k6_pass_and_refusals(tmp_path):
    k6 = write_audit(tmp_path / "ok")
    assert cm.k6_check(tmp_path / "ok") == k6
    write_audit(tmp_path / "bad", tamper=True)
    with pytest.raises(cm.K6Mismatch, match="folds_md5"):
        cm.k6_check(tmp_path / "bad")
    with pytest.raises(cm.K6Mismatch, match="registered_calibration_list_md5"):
        cm.k6_check(tmp_path / "ok", registered=True)         # the registered md5 prefixes of the real audit do not match a toy one
    # a changed vectors file, and a changed test list, are refused too
    write_audit(tmp_path / "v")
    (tmp_path / "v" / "vectors.csv").write_text("site,z_a\nC00,2.0\n")
    with pytest.raises(cm.K6Mismatch, match="vectors_md5"):
        cm.k6_check(tmp_path / "v")
    write_audit(tmp_path / "t")
    s = pd.read_csv(tmp_path / "t" / "sites.csv")
    s.loc[s["site"] == "T00", "role"] = "excluded"
    s.to_csv(tmp_path / "t" / "sites.csv", index=False)
    with pytest.raises(cm.K6Mismatch, match="test_list_md5"):
        cm.k6_check(tmp_path / "t")


def test_stage05b_refuses_on_k6_mismatch(tmp_path):
    write_audit(tmp_path / "bad", tamper=True)
    env = dict(os.environ, FC_AUDIT=str(tmp_path / "bad"), FC_DRY="1", FC_OUT_ROOT=str(tmp_path / "out"), FC_CB_DIR=str(tmp_path / "none"),
               FC_TARGET="GPP", FC_FIT="0", PYTHONPATH=str(ROOT / "src"))
    r = subprocess.run([sys.executable, str(ROOT / "stages" / "05b_cb_models.py")], env=env, capture_output=True, text=True, timeout=120)
    assert r.returncode == 1 and "REFUSE K6" in r.stderr
    assert not list((tmp_path / "out").rglob("fit_*.parquet"))


# ------------------------------------------------------------------ rule and control
def test_rule_and_control_equals_03e_construction(syn):
    """K1-style: the function equals A8qc / A8qc_wm built with the locality functions directly, as stages/03e_locality.py does."""
    calib, test, sites, V = syn
    k = 22
    t, info, iv = T.rule_and_control(calib, test, sites, V, k)
    tn = test.drop(columns=["y"])
    iv0 = tn[["site_id", "date"]].reset_index(drop=True).copy()
    lo, hi, _ = lc.weighted_with_vectors(calib, tn, sites, V, 0.10, k, "cqr_qrf")
    lc.add_arm(iv0, "A8qc", lo, hi)
    iv0.insert(2, "y", test["y"].to_numpy())
    wm = lc.apply_width_matched(iv0, tn, ["A8qc"])
    ps = pd.concat([lc.per_site_arm_floored(iv0, a, 0.10) for a in ("A8qc", "A8qc_wm")], ignore_index=True)
    d_rule = lc.deficit(ps[ps["arm"] == "A8qc"])
    d_wm = lc.deficit(ps[ps["arm"] == "A8qc_wm"])
    assert abs(info["mean_contrast"] - (d_rule - d_wm)) < 1e-12 and abs(t["contrast"].mean() - (d_rule - d_wm)) < 1e-12
    assert abs(info["c"] - wm["A8qc_wm"]["c"]) < 1e-12 and info["width_match_abs_err"] < 1e-9
    a = ps[ps["arm"] == "A8qc"].set_index("site_id")["coverage"]
    assert np.allclose(t.set_index("site_id")["cov_rule"], a.loc[t["site_id"]])
    assert list(t.columns) == ["site_id", "n_days", "cov_rule", "cov_wm", "width_rule", "width_wm", "q_rule", "contrast"]
    assert t["q_rule"].notna().all() and set(iv.columns) >= {"lo_rule", "hi_rule", "lo_wm", "hi_wm", "y", "qrf_q05", "qrf_q95"}
    assert abs(lc.mean_floored_width(iv, "rule") - lc.mean_floored_width(iv, "wm")) < 1e-9


def test_rule_and_control_rejects_response_leak_and_missing_y(syn):
    calib, test, sites, V = syn
    with pytest.raises(AssertionError):
        T.rule_and_control(calib, test.drop(columns=["y"]), sites, V, 22)


def test_geographic_variant_runs(syn):
    calib, test, sites, V = syn
    t, info, _ = T.rule_and_control(calib, test, sites, None, 22)
    assert len(t) == test["site_id"].nunique() and np.isfinite(info["mean_contrast"]) and info["width_match_abs_err"] < 1e-9


def test_k1b_invariance(syn):
    calib, test, sites, V = syn
    r = T.known_answer_k1b(calib, test, sites, V, 22)
    assert r["pass"] and r["other_towers_q_unchanged"] and r["c_unchanged_by_y"] and r["c_depends_on_test_predictions_at_fixed_target"]


def test_rematch_drop_one_and_cluster_equal_brute_force(syn):
    calib, test, sites, V = syn
    t, info, iv = T.rule_and_control(calib, test, sites, V, 22)
    cmap = ct.geo_clusters(sites, sorted(test["site_id"].unique()), 50.0)
    assert len(set(cmap.values())) < len(cmap)                                 # multi-tower clusters exist
    # rematch with every tower kept reproduces the primary exactly
    assert abs(T.rematch(iv, t["site_id"])["mean_contrast"] - info["mean_contrast"]) < 1e-12
    b = T.drop_one(t, iv)
    assert b["tower"] == t.loc[t["contrast"].idxmin(), "site_id"] and b["tower_contrast"] == t["contrast"].min()
    bf = T.rule_and_control(calib, test[test["site_id"] != b["tower"]], sites, V, 22)[1]
    assert abs(b["mean_contrast"] - bf["mean_contrast"]) < 1e-9 and abs(b["c"] - bf["c"]) < 1e-9 and b["n_towers"] == len(t) - 1
    c = T.drop_cluster(t, iv, cmap)
    sums = t.groupby(t["site_id"].map(cmap))["contrast"].sum()
    assert c["cluster"] == sums.idxmin() and abs(c["cluster_sum_contrast"] - sums.min()) < 1e-12
    gone = t.loc[t["site_id"].map(cmap) == sums.idxmin(), "site_id"].tolist()
    assert sorted(c["cluster_towers"]) == sorted(gone)
    bf = T.rule_and_control(calib, test[~test["site_id"].isin(gone)], sites, V, 22)[1]
    assert abs(c["mean_contrast"] - bf["mean_contrast"]) < 1e-9
    kc = T.known_answer_k1c(calib, test, sites, V, 22, cmap)
    assert kc["pass"] and kc["b"]["abs_diff"] <= 1e-9 and kc["c"]["abs_diff"] <= 1e-9


def test_rematch_changes_c_when_a_tower_is_dropped(syn):
    calib, test, sites, V = syn
    t, info, iv = T.rule_and_control(calib, test, sites, V, 22)
    r = T.rematch(iv, t["site_id"].iloc[1:])
    assert r["n_towers"] == len(t) - 1 and r["abs_err"] < 1e-9
    with pytest.raises(ValueError):
        T.rematch(iv, [])


# ------------------------------------------------------------------ studentized bootstrap
def test_studentized_equals_carbonbench_and_direct():
    rng = np.random.default_rng(5)
    v = rng.normal(-0.002, 0.01, 60)
    codes = np.repeat(np.arange(20), 3)
    st = T.studentized(v, codes, 4000, 0)
    assert st["U"] == cb._t_upper(v, codes, np.random.default_rng(0), 4000)       # same arithmetic as the audit's K3c
    # direct computation, written out with loops
    C = 20
    S = np.array([v[codes == c].sum() for c in range(C)])
    n = np.array([(codes == c).sum() for c in range(C)], float)
    m = S.sum() / n.sum()
    se = np.sqrt(C / (C - 1) * ((S - m * n) ** 2).sum()) / n.sum()
    assert abs(st["m"] - m) < 1e-15 and abs(st["m"] - v.mean()) < 1e-15 and abs(st["se"] - se) < 1e-15
    idx = np.random.default_rng(0).integers(0, C, (4000, C))
    ts = []
    for row in idx:
        Sb, nb = S[row], n[row]
        mb = Sb.sum() / nb.sum()
        seb = np.sqrt(C / (C - 1) * ((Sb - mb * nb) ** 2).sum()) / nb.sum()
        ts.append((mb - m) / seb)
    assert abs(st["U"] - (m - np.percentile(ts, 5) * se)) < 1e-12
    assert abs(st["L"] - (m - np.percentile(ts, 95) * se)) < 1e-12 and st["L"] < st["m"] < st["U"]


def test_cluster_codes_and_single_cluster():
    assert T.cluster_codes(["a", "b", "c"], {"a": 7, "b": 7, "c": 2}).tolist() == [0, 0, 1]
    with pytest.raises(KeyError):
        T.cluster_codes(["a", "z"], {"a": 1})
    assert T.studentized([1.0, 2.0], np.array([0, 0]))["U"] == float("inf")


# ------------------------------------------------------------------ secondaries
def test_sign_flip_and_tower_bootstrap_match_hand_computation():
    v = np.array([-0.03, -0.01, 0.002, -0.02, 0.0, -0.015, 0.004, -0.025])
    p = T.sign_flip_p(v, 2000, 0)
    signs = np.random.default_rng(0).integers(0, 2, size=(2000, len(v))) * 2.0 - 1.0
    cnt = sum(float((s * v).mean()) <= v.mean() for s in signs)
    assert p == (1 + cnt) / 2001 and 0 < p < 0.2
    lo, hi = T.tower_bootstrap(v, 1000, 0)
    idx = np.random.default_rng(0).integers(0, len(v), (1000, len(v)))
    assert (lo, hi) == tuple(float(x) for x in np.percentile(v[idx].mean(1), [5, 95]))
    assert T.sign_flip_p(np.full(30, -0.01), 500, 0) <= 1 / 501 * 2


def test_perm_null_formula_and_parallel_equals_serial(syn):
    calib, test, sites, V = syn
    cal = sorted(calib["site_id"].unique())
    t, info, _ = T.rule_and_control(calib, test, sites, V, 22)
    obs = info["mean_contrast"]
    con, p = T.perm_null(calib, test, sites, V, cal, 22, 6, obs, seed=0, n_jobs=1)
    rng = np.random.default_rng(0)
    for i in range(6):
        perm = rng.permutation(len(cal))
        want = T.rule_and_control(calib, test, sites, T.permute_vectors(V, cal, perm), 22)[1]["mean_contrast"]
        assert abs(con[i] - want) < 1e-12
    assert p == (1 + int((con <= obs).sum())) / 7
    Vp = T.permute_vectors(V, cal, np.arange(len(cal))[::-1])
    assert np.array_equal(Vp.loc[cal].to_numpy(), V.loc[cal].to_numpy()[::-1])
    test_ids = sorted(test["site_id"].unique())
    assert np.array_equal(Vp.loc[test_ids].to_numpy(), V.loc[test_ids].to_numpy())              # test rows fixed
    pytest.importorskip("joblib")
    con2, p2 = T.perm_null(calib, test, sites, V, cal, 22, 6, obs, seed=0, n_jobs=2)
    assert np.allclose(con, con2, atol=1e-12) and p == p2


def test_kish_ess_matches_weights_of_the_rule(syn):
    calib, test, sites, V = syn
    cal, tid = sorted(calib["site_id"].unique()), sorted(test["site_id"].unique())
    ess, sb = T.kish_ess_by_tower(V, cal, tid, 22)
    _, _, info = lc.weighted_with_vectors(calib, test.drop(columns=["y"]), sites, V, 0.10, 22, "cqr_qrf")
    assert np.allclose(sb, [info["sum_beta"][s] for s in tid], atol=1e-12)
    d = np.abs(V.loc[cal, "x0"].to_numpy() - V.loc[tid[0], "x0"])
    b = np.sort(d)[21]
    beta = np.exp(-d ** 2 / (2 * b * b))
    assert abs(ess[0] - beta.sum() ** 2 / (beta ** 2).sum()) < 1e-12 and 1.0 <= ess.min() <= ess.max() <= len(cal)


def test_g0_median_control_and_shift(syn):
    calib, test, sites, V = syn
    t, info, iv = T.rule_and_control(calib, test, sites, V, 22)
    g0, q = T.g0_control(calib, test)
    sc = cf.cqr_scores(calib["y"], calib["qrf_q05"], calib["qrf_q95"])
    assert abs(q - cf.calibrate(sc, calib["site_id"].to_numpy(), 0.10, "site_equal")) < 1e-15 and len(g0) == len(t)
    pm, mi = T.median_width_control(iv)
    assert mi["abs_err"] < 1e-9 and len(pm) == len(t)
    med_rule = float(np.median(t["width_rule"]))
    assert abs(med_rule - mi["target_median_width"]) < 1e-9
    own = T.own_score_quantile(iv)
    assert list(own.index) == sorted(t["site_id"]) and np.isfinite(own).all()
    assert -1.0 <= T.spearman_threshold(t["q_rule"], own.loc[t["site_id"]]) <= 1.0
    cal, tid = sorted(calib["site_id"].unique()), sorted(test["site_id"].unique())
    nn, thr, flag = T.covariate_shift(V, cal, tid)
    D = np.abs(V.loc[cal, "x0"].to_numpy()[:, None] - V.loc[cal, "x0"].to_numpy()[None, :])
    np.fill_diagonal(D, np.inf)
    assert abs(thr - np.percentile(D.min(1), 95)) < 1e-12 and (flag == (nn > thr)).all()
    far = V.copy()
    far.loc[tid[0], "x0"] = 50.0
    assert T.covariate_shift(far, cal, tid)[2][0]


# ------------------------------------------------------------------ known answers K2 / K3
def test_k2_planted_detected_and_k3_null_structure():
    r = T.known_answer_k2(POOL, 180, 30, 22, seed=0, n_boot=1000)
    assert r["pass"] and r["U"] < 0 and r["m"] < 0 and r["n_clusters"] < 30
    k3 = T.known_answer_k3(POOL, 180, 30, 22, n_rep=4, seed=100, n_boot=500)
    assert k3["n_rep"] == 4 and 0.0 <= k3["rejection_rate"] <= 1.0 and np.isfinite(k3["mean_contrast"]) and not k3["gated"]
    calib, test, sites, V = T.make_synthetic(20, 10, POOL, seed=1, corr=0.0)
    assert abs(np.corrcoef(V["x0"], np.r_[calib.groupby("site_id")["y"].std(), test.groupby("site_id")["y"].std()])[0, 1]) < 0.9
    assert {"site_id", "date", "y", "qrf_q05", "qrf_q50", "qrf_q95"} <= set(calib.columns)


# ------------------------------------------------------------------ validity and the reporting rule
def good_validity():
    info = {"width_match_abs_err": 1e-15, "n_fallback": 0}
    return T.validity(info, 210, {"rmse_qrf": 1.0, "rmse_clim": 1.5}, {"n_missing": 0, "n_zero_filled": 0}, True)


def planted(U=-0.003, L=-0.006, m=-0.0045, b=-0.004, c=-0.003, valid=True):
    v = good_validity()
    if not valid:
        v = T.validity({"width_match_abs_err": 1e-6, "n_fallback": 0}, 210, {"rmse_qrf": 1.0, "rmse_clim": 1.5},
                       {"n_missing": 0, "n_zero_filled": 0}, True)
    return {"target": "GPP", "k": 22, "n_calibration_towers": 180, "n_test_towers": 210, "n_clusters": 145, "n_trees": 300, "smoke": False,
            "dry": False, "validity": v,
            "primary": {"m": m, "se": 0.002, "L": L, "U": U, "b": {"tower": "US-Xyz", "tower_contrast": -0.1, "contrast": b, "c": 0.1},
                        "c": {"cluster": 7, "cluster_towers": ["US-A", "US-B"], "cluster_sum_contrast": -0.2, "contrast": c, "c": 0.1}}}


SIX = {
    "PASS": dict(U=-0.003, L=-0.006, m=-0.0045, b=-0.004, c=-0.003),
    "RESTS_ON_ONE": dict(U=-0.002, L=-0.006, m=-0.004, b=0.0005, c=-0.003),
    "WORSE": dict(U=0.009, L=0.002, m=0.0055, b=0.004, c=0.005),
    "HALF_EXCLUDED": dict(U=0.002, L=-0.0005, m=0.0008, b=0.0005, c=0.0009),
    "INCONCLUSIVE": dict(U=0.004, L=-0.0035, m=0.0003, b=0.0001, c=0.0002),
    "NOT_READ": dict(U=-0.003, L=-0.006, m=-0.0045, b=-0.004, c=-0.003, valid=False),
}


@pytest.mark.parametrize("verdict", list(SIX))
def test_reporting_six_planted_summaries(verdict):
    r = T.reporting(planted(**SIX[verdict]))
    assert r["verdict"] == verdict
    if verdict == "RESTS_ON_ONE":
        assert r["sentence"].startswith("a gain is present but rests on one tower or one cluster") and "US-Xyz" in r["sentence"]
        assert "cluster 7" not in r["sentence"]                      # (c) holds, so only the tower is named
    elif verdict in ("WORSE", "HALF_EXCLUDED", "INCONCLUSIVE"):
        assert r["sentence"] == T.SENTENCES[verdict] and "no effect" not in r["sentence"]
    elif verdict == "NOT_READ":
        assert "width_match_error" in r["sentence"]
    else:
        assert r["sentence"].startswith("PASS") and r["conditions"] == {"a": True, "b": True, "c": True}


def test_reporting_boundaries_and_validity_gate_first():
    assert T.reporting(planted(U=0.0, L=-0.01, m=-0.005, b=-0.004, c=-0.003))["verdict"] == "INCONCLUSIVE"     # U = 0 is not < 0
    assert T.reporting(planted(U=0.001, L=-0.0008, m=0.0, b=0, c=0))["verdict"] == "INCONCLUSIVE"              # L = -0.0008 is not > -0.0008
    assert T.reporting(planted(U=0.001, L=-0.00079, m=0.0, b=0, c=0))["verdict"] == "HALF_EXCLUDED"
    assert T.reporting(planted(U=0.001, L=1e-9, m=0.0, b=0, c=0))["verdict"] == "WORSE"
    assert T.reporting(planted(U=-0.001, L=-0.006, m=-0.003, b=0.001, c=0.001))["sentence"].count("cluster 7") == 1
    bad = planted(valid=False)
    assert T.reporting(bad)["verdict"] == "NOT_READ"
    v = T.validity({"width_match_abs_err": 0.0, "n_fallback": 11}, 210, {"rmse_qrf": 1.0, "rmse_clim": 1.5}, {"n_missing": 0, "n_zero_filled": 0}, True)
    assert v["all_pass"] and v["checks"]["threshold_fallbacks"]["limit"] == 11
    assert not T.validity({"width_match_abs_err": 0.0, "n_fallback": 12}, 210, {"rmse_qrf": 1.0, "rmse_clim": 1.5},
                          {"n_missing": 0, "n_zero_filled": 0}, True)["all_pass"]
    assert not T.validity({"width_match_abs_err": 0.0, "n_fallback": 0}, 210, {"rmse_qrf": 2.0, "rmse_clim": 1.5},
                          {"n_missing": 0, "n_zero_filled": 0}, True)["all_pass"]
    assert not T.validity({"width_match_abs_err": 0.0, "n_fallback": 0}, 210, {"rmse_qrf": 1.0, "rmse_clim": 1.5},
                          {"n_missing": 0, "n_zero_filled": 1}, True)["all_pass"]
    assert not T.validity({"width_match_abs_err": 0.0, "n_fallback": 0}, 210, {"rmse_qrf": 1.0, "rmse_clim": 1.5},
                          {"n_missing": 0, "n_zero_filled": 0}, False)["all_pass"]


# ------------------------------------------------------------------ the reader
def load_reader():
    spec = importlib.util.spec_from_file_location("read05c", ROOT / "stages" / "05c_read.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def write_run(d, verdict, ka_ok=True):
    d.mkdir(parents=True, exist_ok=True)
    s = planted(**SIX[verdict])
    rep = T.reporting(s)
    s["verdict"], s["sentence"], s["conditions"] = rep["verdict"], rep["sentence"], rep["conditions"]
    (d / "summary.json").write_text(json.dumps(s))
    ka = {"skip_k1": False, "k1": {c: {"cell": c, "mean_contrast": -0.0015, "expected": -0.0015, "abs_diff": 0.0, "pass": True}
                                   for c in ("spatial_GPP", "TA40_GPP")},
          "k1b": {"source": "03e spatial_GPP", "pass": True}, "k1c": {"source": "03e spatial_GPP", "pass": True, "b": {"abs_diff": 0.0}, "c": {"abs_diff": 0.0}},
          "k2": {"pass": True, "U": -0.03}, "k3": {"pass": ka_ok, "rejection_rate": 0.0 if ka_ok else 0.2, "n_rep": 200, "gated": True,
                                                   "mean_contrast": 0.002}, "all_pass": ka_ok}
    (d / "known_answers.json").write_text(json.dumps(ka))
    pd.DataFrame([("S1", "permutation p", 0.01, "x")], columns=["id", "item", "value", "detail"]).to_csv(d / "secondaries.csv", index=False)


def test_reader_prints_verdict_and_exit_codes(tmp_path, capsys):
    rd = load_reader()
    write_run(tmp_path / "pass", "PASS")
    assert rd.main([str(tmp_path / "pass")]) == 0
    out = capsys.readouterr().out
    assert "ARTIFACT" in out and "md5=" in out and "VERDICT PASS" in out and "VALIDITY" in out and "KNOWN ANSWERS" in out
    assert "(a) studentized upper bound" in out and "(b) without tower US-Xyz" in out and "(c) without cluster 7" in out and "SECONDARIES" in out
    write_run(tmp_path / "notread", "NOT_READ")
    assert rd.main([str(tmp_path / "notread")]) == 1
    assert "VERDICT NOT_READ" in capsys.readouterr().out
    write_run(tmp_path / "ka", "PASS", ka_ok=False)
    assert rd.main([str(tmp_path / "ka")]) == 1
    capsys.readouterr()
    write_run(tmp_path / "mm", "WORSE")
    s = json.loads((tmp_path / "mm" / "summary.json").read_text())
    s["verdict"] = "PASS"
    (tmp_path / "mm" / "summary.json").write_text(json.dumps(s))
    assert rd.main([str(tmp_path / "mm")]) == 1 and "MISMATCH" in capsys.readouterr().out
    assert rd.main([str(tmp_path / "absent")]) == 1
    for v in ("RESTS_ON_ONE", "HALF_EXCLUDED", "INCONCLUSIVE", "WORSE"):
        write_run(tmp_path / v, v)
        assert rd.main([str(tmp_path / v)]) == 0
        assert f"VERDICT {v}" in capsys.readouterr().out


# ------------------------------------------------------------------ K1 plumbing of the stage on a toy copy of the 03e inputs
def test_stage_k1_identity_on_toy_03e_inputs(tmp_path):
    spec = importlib.util.spec_from_file_location("stage05c", ROOT / "stages" / "05c_cb_test.py")
    st = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(st)
    calib, test, sites, _ = T.make_synthetic(60, 12, POOL, seed=11, corr=1.0, max_days=40)
    rng = np.random.default_rng(2)
    ids = sorted(set(calib["site_id"]) | set(test["site_id"]))
    shift = dict(zip(ids, rng.normal(0, 1, len(ids))))
    dr = []
    for s in ids:
        d = pd.DataFrame(rng.normal(shift[s], 1, (30, len(lc.DRIVER_COLS))), columns=lc.DRIVER_COLS)
        d.insert(0, "site_id", s)
        dr.append(d)
    drivers = pd.concat(dr, ignore_index=True)
    for cell in ("spatial_GPP", "TA40_GPP"):
        pd_ = pd.concat([calib.assign(role="calib", fit="0"), test.assign(role="test", fit="full")], ignore_index=True)
        d = tmp_path / "runs" / "stage02" / cell
        d.mkdir(parents=True)
        pd_.to_parquet(d / "preds.parquet")
        # the 03e construction, written out with the locality functions
        cal_sites = sorted(calib["site_id"].unique())
        C = lc.zscore_nontest(lc.driver_vectors(drivers), cal_sites)
        V, _ = lc.fill_calibration(C, cal_sites)
        tn = test.drop(columns=["y"])
        iv = tn[["site_id", "date"]].reset_index(drop=True).copy()
        lo, hi, _ = lc.weighted_with_vectors(calib, tn, sites, V, 0.10, 20, "cqr_qrf")
        lc.add_arm(iv, "A8qc", lo, hi)
        iv.insert(2, "y", test["y"].to_numpy())
        lc.apply_width_matched(iv, tn, ["A8qc"])
        ps = pd.concat([lc.per_site_arm_floored(iv, a, 0.10) for a in ("A8qc", "A8qc_wm")], ignore_index=True)
        delta = lc.deficit(ps[ps["arm"] == "A8qc_wm"]) - lc.deficit(ps[ps["arm"] == "A8qc"])
        c3 = tmp_path / "runs" / "stage03e" / cell
        c3.mkdir(parents=True)
        pd.DataFrame([("A8q", "A8q_wm", "mean_deficit", 0.5), ("A8qc", "A8qc_wm", "mean_deficit", delta)],
                     columns=["first", "second", "column", "delta"]).to_csv(c3 / "contrasts.csv", index=False)
    (tmp_path / "data" / "daily").mkdir(parents=True)
    sites.to_csv(tmp_path / "data" / "daily" / "sites.csv", index=False)
    drivers.to_parquet(tmp_path / "data" / "daily" / "daily.parquet")
    for cell in ("spatial_GPP", "TA40_GPP"):
        r, data = st.k1_identity(tmp_path, cell)
        assert r["pass"] and r["abs_diff"] < 1e-12 and r["n_calibration_zero_filled"] == 0 and r["n_towers"] == 12
        assert abs(r["mean_contrast"] - r["expected"]) < 1e-12        # expected = -delta of the csv row (A8qc, A8qc_wm, mean_deficit)
    # a wrong registered value is caught
    c3 = tmp_path / "runs" / "stage03e" / "spatial_GPP" / "contrasts.csv"
    df = pd.read_csv(c3)
    df.loc[df["first"] == "A8qc", "delta"] += 1e-6
    df.to_csv(c3, index=False)
    assert not st.k1_identity(tmp_path, "spatial_GPP")[0]["pass"]
