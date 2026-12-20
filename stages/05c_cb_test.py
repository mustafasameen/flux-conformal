"""Stage 05c: the confirmatory CarbonBench independent-tower test of the climate-driver weighting.

Order: K6 md5 checks; clusters equal the audit's; GPP fit files; validity inputs; known answers (K1 on the 03e inputs, K1b, K1c, K2, K3)
BEFORE any CarbonBench contrast (any failure exits 1); the primary; S1-S11; outputs. Refuses to overwrite summary.json.
Env: FC_ROOT, FC_AUDIT, FC_MODELS (runs/stage05b_cb_models), FC_CB_DIR, FC_OUT_ROOT (runs/stage05c_cb_test; outputs in <out>/GPP),
FC_N_BOOT (4000), FC_N_PERM (1000), FC_K3_REP (200), FC_N_THREADS, FC_ALLOW_SMOKE, FC_ALLOW_NO_S10, FC_DRY, FC_SKIP_K1 (needs FC_DRY=1).
"""
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from fluxcp import carbonbench as cb  # noqa: E402
from fluxcp import cbmodel as cm  # noqa: E402
from fluxcp import cbtest as ctst  # noqa: E402
from fluxcp import controls as ct  # noqa: E402
from fluxcp import locality as lc  # noqa: E402

TARGET = "GPP"
K1_CELLS = ["spatial_GPP", "TA40_GPP"]


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def die(msg):
    print("FAIL " + msg, flush=True)
    sys.exit(1)


def clean(o):
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, (float, np.floating)):
        f = float(o)
        return f if np.isfinite(f) else (None if np.isnan(f) else ("inf" if f > 0 else "-inf"))
    return o


def wjson(obj, path):
    Path(path).write_text(json.dumps(clean(obj), indent=1))


# ------------------------------------------------------------------ inputs
def load_fits(models_dir, target, allow_smoke, quiet=False):
    """All 11 fit files of one target: complete, one config (fit apart), one code md5, 300 trees unless smoke is allowed.
    Returns (calib frame from the ten fold fits, full frame, metas)."""
    d = Path(models_dir) / target
    metas, parts = {}, {}
    for f in cm.FIT_IDS:
        js, pq = d / f"fit_{f}.json", d / f"fit_{f}.parquet"
        if not js.exists() or not pq.exists():
            die(f"missing fit file {pq} or {js}")
        m = json.loads(js.read_text())
        if m.get("complete") is not True:
            die(f"{js} is not complete")
        metas[f], parts[f] = m, pq
    base = {k: v for k, v in metas["0"]["config"].items() if k != "fit"}
    for f, m in metas.items():
        if {k: v for k, v in m["config"].items() if k != "fit"} != base:
            die(f"fit {f} was run with a different config")
        if m["code_md5"] != metas["0"]["code_md5"]:
            die(f"fit {f} has a different code md5")
        if m["n_trees"] != metas["0"]["n_trees"]:
            die(f"fit {f} has a different n_trees")
        if m.get("input_md5") != metas["0"].get("input_md5"):
            die(f"fit {f} was run on different inputs")
    n_trees = metas["0"]["n_trees"]
    if n_trees != 300 and not allow_smoke:
        die(f"fits have n_trees={n_trees}; FC_ALLOW_SMOKE=1 is needed for a smoke run")
    folds = [pd.read_parquet(parts[f]) for f in cm.FIT_IDS[:10]]
    full = pd.read_parquet(parts["full"])
    calib = pd.concat(folds, ignore_index=True)
    if set(calib["role"]) != {"calib"} or not set(full["role"]) <= {"test", "excluded"}:
        die("unexpected roles in the fit files")
    return calib, full, metas


def prep(df):
    return df.rename(columns={"site": "site_id"}).reset_index(drop=True)


# ------------------------------------------------------------------ known answers
def k1_identity(root, cell, tol=1e-9):
    """K1: the 05c rule-and-control function on 03e's saved predictions and climate vectors at k = 20 reproduces the A8qc vs A8qc_wm
    mean_deficit contrast of runs/stage03e (sign flipped) to 1e-9. Returns (result, data) with data for K1b/K1c."""
    preds = pd.read_parquet(root / "runs" / "stage02" / cell / "preds.parquet")
    preds["fit"] = preds["fit"].astype(str)
    sites_all = pd.read_csv(root / "data" / "daily" / "sites.csv")
    calib = preds[preds["role"] == "calib"].reset_index(drop=True)
    test = preds[preds["role"] == "test"].reset_index(drop=True)
    cal_sites = sorted(calib["site_id"].unique())
    drivers = pd.read_parquet(root / "data" / "daily" / "daily.parquet", columns=["site_id"] + lc.DRIVER_COLS)
    C = lc.zscore_nontest(lc.driver_vectors(drivers), cal_sites)
    V, filled = lc.fill_calibration(C, cal_sites)
    t, info, _ = ctst.rule_and_control(calib, test, sites_all, V, 20)
    con = pd.read_csv(root / "runs" / "stage03e" / cell / "contrasts.csv")
    row = con[(con["first"] == "A8qc") & (con["second"] == "A8qc_wm") & (con["column"] == "mean_deficit")]
    assert len(row) == 1, f"{cell}: contrasts.csv has {len(row)} rows for A8qc vs A8qc_wm mean_deficit"
    expect = -float(row["delta"].iloc[0])
    res = {"cell": cell, "mean_contrast": info["mean_contrast"], "expected": expect, "abs_diff": abs(info["mean_contrast"] - expect),
           "n_towers": info["n_towers"], "n_calibration_zero_filled": len(filled), "pass": bool(abs(info["mean_contrast"] - expect) <= tol)}
    return res, (calib, test, sites_all, V)


def run_known_answers(root, pool, K_cal, n_test, k, skip_k1, k3_rep, n_boot):
    ka = {"skip_k1": bool(skip_k1)}
    data = None
    # synthetic fixtures (K1b/K1c when K1 is skipped, K2, K3) are floored at the registered scale (180 calibration towers, k = 22):
    # with few towers a Gaussian kernel puts too little mass near the test tower, every threshold is +inf and the rule degenerates to
    # the site-equal threshold, which is the control itself
    n_cal_syn = max(K_cal, 180)
    k_syn = cb.k_rule(n_cal_syn)
    ka["synthetic_scale"] = {"n_cal": n_cal_syn, "n_test": n_test, "k": k_syn}
    if skip_k1:
        print("!!!!!!!! K1 SKIPPED (FC_SKIP_K1=1, FC_DRY=1): the 03e identity was NOT checked; K1b and K1c run on a synthetic fixture !!!!!!!!",
              flush=True)
        ka["k1"] = {"skipped": True}
    else:
        ka["k1"] = {}
        for cell in K1_CELLS:
            t0 = time.time()
            res, d = k1_identity(root, cell)
            ka["k1"][cell] = res
            if cell == K1_CELLS[0]:
                data = d
            print(f"K1 {cell}: contrast {res['mean_contrast']:+.12f} expected {res['expected']:+.12f} diff {res['abs_diff']:.2e} "
                  f"{'PASS' if res['pass'] else 'FAIL'} ({time.time() - t0:.0f}s)", flush=True)
        ka["k1"]["pass"] = all(ka["k1"][c]["pass"] for c in K1_CELLS)
    if data is None:
        calib, test, sites, V = ctst.make_synthetic(n_cal_syn, 40, pool, seed=7, corr=1.0, max_days=100)
        data, src = (calib, test, sites, V), "synthetic"
    else:
        src = "03e spatial_GPP"
    calib, test, sites, V = data
    cmap = ct.geo_clusters(sites, sorted(test["site_id"].unique()), 50.0)
    kk = 20 if not skip_k1 else k_syn
    ka["k1b"] = {"source": src, **ctst.known_answer_k1b(calib, test, sites, V, kk)}
    print(f"K1b ({src}): {'PASS' if ka['k1b']['pass'] else 'FAIL'} {json.dumps(clean({a: b for a, b in ka['k1b'].items() if a != 'source'}))}", flush=True)
    ka["k1c"] = {"source": src, **ctst.known_answer_k1c(calib, test, sites, V, kk, cmap)}
    print(f"K1c ({src}): {'PASS' if ka['k1c']['pass'] else 'FAIL'} b_diff={ka['k1c']['b']['abs_diff']:.2e} c_diff={ka['k1c']['c']['abs_diff']:.2e}",
          flush=True)
    t0 = time.time()
    ka["k2"] = ctst.known_answer_k2(pool, n_cal_syn, n_test, k_syn, n_boot=n_boot)
    print(f"K2 planted: U={ka['k2']['U']:+.5f} m={ka['k2']['m']:+.5f} {'PASS' if ka['k2']['pass'] else 'FAIL'} ({time.time() - t0:.0f}s)", flush=True)
    t0 = time.time()
    ka["k3"] = ctst.known_answer_k3(pool, n_cal_syn, n_test, k_syn, n_rep=k3_rep, n_boot=n_boot)
    print(f"K3 null: rejection rate {ka['k3']['rejection_rate']:.3f} over {k3_rep} replicates (gated={ka['k3']['gated']}), "
          f"mean contrast {ka['k3']['mean_contrast']:+.6f} {'PASS' if ka['k3']['pass'] else 'FAIL'} ({time.time() - t0:.0f}s)", flush=True)
    parts = [ka["k1b"]["pass"], ka["k1c"]["pass"], ka["k2"]["pass"], ka["k3"]["pass"]] + ([] if skip_k1 else [ka["k1"]["pass"]])
    ka["all_pass"] = bool(all(parts))
    return ka


# ------------------------------------------------------------------ main
def main():
    t_start = time.time()
    root = Path(os.environ.get("FC_ROOT", str(HERE)))
    dry = os.environ.get("FC_DRY", "0") == "1"
    skip_k1 = os.environ.get("FC_SKIP_K1", "0") == "1"
    if skip_k1 and not dry:
        die("REFUSE: FC_SKIP_K1=1 is allowed only with FC_DRY=1")
    allow_smoke = os.environ.get("FC_ALLOW_SMOKE", "0") == "1"
    allow_no_s10 = os.environ.get("FC_ALLOW_NO_S10", "0") == "1"
    audit = Path(os.environ.get("FC_AUDIT", str(root / "runs" / "stage05a_cb_audit")))
    models_dir = Path(os.environ.get("FC_MODELS", str(root / ("runs/stage05b_cb_models_dry" if dry else "runs/stage05b_cb_models"))))
    cb_dir = Path(os.environ.get("FC_CB_DIR", str(root / "data" / "carbonbench")))
    out_root = Path(os.environ.get("FC_OUT_ROOT", str(root / ("runs/stage05c_cb_test_dry" if dry else "runs/stage05c_cb_test"))))
    out = out_root / TARGET
    n_boot = int(os.environ.get("FC_N_BOOT", "4000"))
    n_perm = int(os.environ.get("FC_N_PERM", "1000"))
    k3_rep = int(os.environ.get("FC_K3_REP", "200"))
    n_jobs = int(os.environ.get("FC_N_THREADS", os.environ.get("SLURM_CPUS_PER_TASK", "1")))
    t_iso = _now()
    print(f"ARTIFACT BANNER stage 05c root={root} audit={audit} models={models_dir} cb_dir={cb_dir} out={out} n_boot={n_boot} "
          f"n_perm={n_perm} k3_rep={k3_rep} n_jobs={n_jobs} dry={dry} skip_k1={skip_k1} allow_smoke={allow_smoke} start={t_iso}", flush=True)
    if (out / "summary.json").exists():
        die(f"{out / 'summary.json'} exists; refusing to overwrite")
    out.mkdir(parents=True, exist_ok=True)

    # ---- K6
    try:
        k6 = cm.k6_check(audit, registered=not dry)
    except (cm.K6Mismatch, FileNotFoundError, KeyError) as e:
        die(f"REFUSE K6: {e}")
    k = int(k6["k"])
    print("K6 PASS " + json.dumps(k6), flush=True)

    # ---- sites, clusters (equal to the audit's as partitions)
    sites_a = pd.read_csv(audit / "sites.csv")
    sites_cb = sites_a.rename(columns={"site": "site_id", "lat": "tower_lat", "lon": "tower_lon"})[["site_id", "tower_lat", "tower_lon"]]
    cal_ids = sorted(sites_a.loc[sites_a["role"] == "calibration", "site"])
    test_ids = sorted(sites_a.loc[sites_a["role"] == "test", "site"])
    cmap = ct.geo_clusters(sites_cb, test_ids, 50.0)
    cl_a = pd.read_csv(audit / "clusters.csv")

    def part(m):
        g = {}
        for s, c in m.items():
            g.setdefault(c, set()).add(s)
        return {frozenset(v) for v in g.values()}

    clusters_equal = part(cmap) == part(dict(zip(cl_a["site_id"], cl_a["cluster"])))
    print(f"CLUSTERS test towers {len(test_ids)}, clusters {len(set(cmap.values()))}, equal to audit clusters.csv: {clusters_equal}", flush=True)

    # ---- fits
    calib_all, full, metas = load_fits(models_dir, TARGET, allow_smoke)
    folds = pd.read_csv(audit / "folds.csv")
    assert set(calib_all["site"]) == set(cal_ids), "calibration rows do not cover exactly the audit's calibration towers"
    assert set(full.loc[full["role"] == "test", "site"]) == set(test_ids), "full-fit test rows differ from the audit's test list"
    fold_of = dict(zip(folds["site"], folds["fold"]))
    fit_of = calib_all.groupby("site")["fit"].agg(lambda s: sorted(set(s)))
    assert all(v == [str(fold_of[s])] for s, v in fit_of.items()), "a calibration tower sits in a fit that is not its fold"
    calib = prep(calib_all)
    test_rows = prep(full[full["role"] == "test"])
    print(f"FITS {TARGET}: n_trees={metas['0']['n_trees']} calib rows {len(calib)} ({calib['site_id'].nunique()} towers), test rows "
          f"{len(test_rows)} ({test_rows['site_id'].nunique()} towers), excluded rows {int((full['role'] == 'excluded').sum())}", flush=True)
    s10 = {}
    for tg in ("RECO", "NEE"):
        have = all((models_dir / tg / f"fit_{f}.json").exists() and (models_dir / tg / f"fit_{f}.parquet").exists() for f in cm.FIT_IDS)
        s10[tg] = have
    if not all(s10.values()) and not allow_no_s10:
        die(f"S10 inputs missing ({s10}) under {models_dir}; run RECO and NEE or set FC_ALLOW_NO_S10=1")

    # ---- vectors
    vec = pd.read_csv(audit / "vectors.csv").set_index("site")
    zc = [c for c in vec.columns if c.startswith("z_")]
    V = vec[zc].astype(float)
    need = cal_ids + test_ids
    n_missing = int(sum((s not in V.index) or (not np.isfinite(V.loc[s].to_numpy()).all()) for s in need))
    _, filled = lc.fill_calibration(V.reindex(sorted(set(V.index) | set(cal_ids))), cal_ids)
    vectors = {"n_missing": n_missing, "n_zero_filled": len(filled)}
    print(f"VECTORS dim={len(zc)} towers={len(V)} missing={n_missing} zero_filled={len(filled)}", flush=True)
    if n_missing:
        die("a calibration or test tower has no finite vector")

    # ---- red line (QRF median vs IGBP x month climatology, calibration rows, QC = 1)
    red = {"rmse_qrf": ctst.rmse(calib["qrf_q50"], calib["y"]), "rmse_clim": ctst.rmse(calib["clim"], calib["y"]),
           "n_rows": int(len(calib))}
    print(f"RED LINE rmse qrf_q50={red['rmse_qrf']:.4f} clim={red['rmse_clim']:.4f} (calibration rows {red['n_rows']})", flush=True)

    # ---- known answers, before any CarbonBench contrast
    n_qc1 = sites_a.loc[sites_a["role"] == "test", "n_qc1"].to_numpy(int)
    ka = run_known_answers(root, n_qc1, len(cal_ids), len(test_ids), k, skip_k1, k3_rep, n_boot)
    wjson(ka, out / "known_answers.json")
    if not ka["all_pass"]:
        die("a known answer failed; the CarbonBench contrast was NOT computed (see known_answers.json)")
    print("KNOWN ANSWERS all PASS", flush=True)

    # ---- primary
    t0 = time.time()
    t, info, iv = ctst.rule_and_control(calib, test_rows, sites_cb, V, k)
    codes = ctst.cluster_codes(t["site_id"], cmap)
    st = ctst.studentized(t["contrast"], codes, n_boot, 0)
    b = ctst.drop_one(t, iv)
    c = ctst.drop_cluster(t, iv, cmap)
    prim = {**st, "b": {"tower": b["tower"], "tower_contrast": b["tower_contrast"], "contrast": b["mean_contrast"], "c": b["c"]},
            "c": {"cluster": c["cluster"], "cluster_towers": c["cluster_towers"], "cluster_sum_contrast": c["cluster_sum_contrast"],
                  "contrast": c["mean_contrast"], "c": c["c"]}}
    val = ctst.validity(info, len(test_ids), red, vectors, clusters_equal)
    summ = {"target": TARGET, "k": k, "n_calibration_towers": len(cal_ids), "n_test_towers": len(t), "n_clusters": st["n_clusters"],
            "n_boot": n_boot, "primary": prim, "rule_and_control": info, "validity": val,
            "n_trees": metas["0"]["n_trees"], "smoke": bool(metas["0"]["n_trees"] != 300), "dry": dry,
            "known_answers_all_pass": ka["all_pass"], "started_utc": t_iso}
    rep = ctst.reporting(summ)
    summ["verdict"], summ["sentence"], summ["conditions"] = rep["verdict"], rep["sentence"], rep["conditions"]
    wjson(summ, out / "primary.json")      # kept even if a secondary fails; summary.json is written last
    print(f"PRIMARY m={st['m']:+.6f} SE={st['se']:.6f} 90% [{st['L']:+.6f}, {st['U']:+.6f}] | (b) without {b['tower']}: "
          f"{b['mean_contrast']:+.6f} | (c) without cluster {c['cluster']} ({len(c['cluster_towers'])} towers): {c['mean_contrast']:+.6f} "
          f"| c={info['c']:.6f} wm_err={info['width_match_abs_err']:.2e} fallbacks={info['n_fallback']} ({time.time() - t0:.0f}s)", flush=True)
    print(f"VERDICT {rep['verdict']}: {rep['sentence']}", flush=True)

    # ---- tables of the primary
    own = ctst.own_score_quantile(iv)
    pt = t.copy()
    pt["cluster"] = pt["site_id"].map(cmap)
    pt["own_q90"] = pt["site_id"].map(own)
    nn, thr, flag = ctst.covariate_shift(V, cal_ids, list(pt["site_id"]))
    pt["nn_dist_cal"] = nn
    pt["shifted"] = flag
    pt.to_csv(out / "per_tower.csv", index=False, float_format="%.12g")
    iv.to_parquet(out / "intervals.parquet", index=False)

    # ---- secondaries
    sec = []

    def add(sid, item, value, detail=""):
        sec.append((sid, item, value, detail))
        print(f"  {sid} {item}: {value} {detail}", flush=True)

    obs = float(t["contrast"].mean())
    t0 = time.time()
    con, p1 = ctst.perm_null(calib, test_rows, sites_cb, V, cal_ids, k, n_perm, obs, seed=0, n_jobs=n_jobs)
    pd.DataFrame({"draw": np.arange(n_perm), "contrast": con}).to_csv(out / "perm.csv", index=False, float_format="%.12g")
    add("S1", "permutation p", p1, f"(1 + #{{perm <= observed}}) / {n_perm + 1}; mean perm contrast {con.mean():+.6f}, observed {obs:+.6f} ({time.time() - t0:.0f}s)")
    t_geo, i_geo, _ = ctst.rule_and_control(calib, test_rows, sites_cb, None, k)
    s2 = ctst.studentized(t_geo["contrast"], ctst.cluster_codes(t_geo["site_id"], cmap), n_boot, 0)
    add("S2", "geographic kernel contrast", i_geo["mean_contrast"], f"k={k}; own width-matched control; 90% [{s2['L']:+.6f}, {s2['U']:+.6f}]; fallbacks {i_geo['n_fallback']}")
    lo90, hi90 = ctst.tower_bootstrap(t["contrast"], n_boot, 0)
    add("S3", "tower-level bootstrap 90% interval", f"[{lo90:+.6f}, {hi90:+.6f}]", f"{n_boot} draws seed 0")
    add("S3", "sign-flip p (one-sided)", ctst.sign_flip_p(t["contrast"], 10000, 0), "10000 sign vectors seed 0")
    if k == 20:
        c20 = obs
    else:
        c20 = ctst.rule_and_control(calib, test_rows, sites_cb, V, 20)[1]["mean_contrast"]
    add("S4", "contrast at k=20", c20, "")
    ess, _ = ctst.kish_ess_by_tower(V, cal_ids, list(t["site_id"]), k)
    add("S4", "median Kish effective number of calibration towers", float(np.median(ess)), f"k={k}; min {ess.min():.2f} max {ess.max():.2f}")
    add("S5", "Spearman(rule threshold, own 90% score quantile)", ctst.spearman_threshold(pt["q_rule"], pt["own_q90"]), f"{len(pt)} towers")
    g0, q0 = ctst.g0_control(calib, test_rows)
    d_g0 = float(np.maximum(0.0, 0.9 - g0["coverage"]).mean())
    d_rule, d_wm = float(np.maximum(0.0, 0.9 - t["cov_rule"]).mean()), float(np.maximum(0.0, 0.9 - t["cov_wm"]).mean())
    add("S6", "G0 deficit", d_g0, f"q={q0:.4f}; G0 mean width {g0['mean_width'].mean():.4f}; rule deficit {d_rule:.6f}, width-matched {d_wm:.6f}; rule minus G0 {d_rule - d_g0:+.6f}")
    pm, mi = ctst.median_width_control(iv)
    con_med = float(np.mean(np.maximum(0.0, 0.9 - t["cov_rule"].to_numpy()) - np.maximum(0.0, 0.9 - pm["coverage"].to_numpy())))
    add("S7", "median-width matched contrast", con_med, f"c={mi['c']:.6f}; median width {mi['achieved_median_width']:.6f} vs rule {mi['target_median_width']:.6f}")
    big = t.loc[t["n_days"] >= 100, "site_id"].tolist()
    r8 = ctst.rematch(iv, big)
    add("S8", "towers with >= 100 QC = 1 days: contrast (c rematched)", r8["mean_contrast"], f"{len(big)} towers")

    # S9: radius 1 km and 10 km, with vectors rebuilt from the rows and checked against the audit's
    t0 = time.time()
    rows, _ = cm.load_rows(cb_dir)
    roles_c = sites_a[sites_a["role"].isin(["calibration", "test", "excluded"])][["site", "role"]].copy()
    roles_c["role"] = roles_c["role"].replace({"excluded": "test"})
    jv = rows[["site", *cb.PREDICTORS]].assign(complete=True)
    _, zall = cb.tower_vectors(jv, roles_c)
    del rows, jv
    zall.columns = ["z_" + c_ for c_ in zall.columns]
    shared = [s for s in V.index if s in zall.index]
    diff = float(np.abs(zall.loc[shared, zc].to_numpy() - V.loc[shared, zc].to_numpy()).max())
    ok = bool(np.allclose(zall.loc[shared, zc].to_numpy(), V.loc[shared, zc].to_numpy(), rtol=1e-10, atol=1e-10))
    add("S9", "rebuilt vectors equal the audit's on shared towers", ok, f"{len(shared)} towers, max abs diff {diff:.2e}, {time.time() - t0:.0f}s")
    # the audit's vectors stay authoritative wherever they exist (the primary used them); rebuilt vectors fill only the towers the
    # audit has no vector for (test at 1 km but excluded at 5 km). A sanity failure skips S9 and keeps the other secondaries.
    s9_ok = diff <= 1e-6
    zuse = pd.concat([V[zc], zall.loc[[s for s in zall.index if s not in V.index], zc]])
    for r in (("1", "10") if s9_ok else ()):
        ro = pd.read_csv(audit / f"roles_{r}km.csv")
        ids = sorted(ro.loc[ro["role"] == "test", "site"])
        tr = prep(full[full["site"].isin(ids)])
        assert set(tr["site_id"]) == set(ids), f"full fit lacks rows for some {r}-km test towers"
        tt, ii, _ = ctst.rule_and_control(calib, tr, sites_cb, zuse, k)
        cm_r = ct.geo_clusters(sites_cb, ids, 50.0)
        sr = ctst.studentized(tt["contrast"], ctst.cluster_codes(tt["site_id"], cm_r), n_boot, 0)
        add("S9", f"overlap radius {r} km contrast", ii["mean_contrast"], f"{len(ids)} towers, 90% [{sr['L']:+.6f}, {sr['U']:+.6f}], fallbacks {ii['n_fallback']}")
    if not s9_ok:
        add("S9", "overlap radius 1 km / 10 km", "SKIPPED", f"rebuilt vectors differ from the audit's by {diff:.2e} > 1e-6")

    # S10: RECO and NEE, point contrasts only
    for tg in ("RECO", "NEE"):
        if not s10[tg]:
            add("S10", f"{tg} contrast", "MISSING", "fit files absent (FC_ALLOW_NO_S10=1)")
            continue
        cal_t, full_t, _ = load_fits(models_dir, tg, allow_smoke)
        tt, ii, _ = ctst.rule_and_control(prep(cal_t), prep(full_t[full_t["role"] == "test"]), sites_cb, V, k)
        add("S10", f"{tg} contrast (point value, no interval)", ii["mean_contrast"], f"{ii['n_towers']} towers")

    # S11: covariate shift
    sh = pt["shifted"].to_numpy(bool)
    add("S11", "share of test towers beyond the calibration 95th-percentile nearest-neighbour distance", float(sh.mean()), f"{int(sh.sum())} of {len(sh)}; threshold {thr:.4f}")
    for name, m in (("shifted", sh), ("not shifted", ~sh)):
        if m.any():
            add("S11", f"{name}: coverage rule / wm, deficit rule / wm, contrast",
                f"{pt.loc[m, 'cov_rule'].mean():.4f} / {pt.loc[m, 'cov_wm'].mean():.4f}, {np.maximum(0, 0.9 - pt.loc[m, 'cov_rule']).mean():.6f} / "
                f"{np.maximum(0, 0.9 - pt.loc[m, 'cov_wm']).mean():.6f}, {pt.loc[m, 'contrast'].mean():+.6f}", f"{int(m.sum())} towers")
    tr_full = full[full["role"] == "test"]
    add("S11", "test-tower RMSE: QRF median / climatology", f"{ctst.rmse(tr_full['qrf_q50'], tr_full['y']):.4f} / {ctst.rmse(tr_full['clim'], tr_full['y']):.4f}",
        f"{len(tr_full)} rows")
    pd.DataFrame(sec, columns=["id", "item", "value", "detail"]).to_csv(out / "secondaries.csv", index=False)

    # ---- manifest and summary
    code_files = ["src/fluxcp/cbtest.py", "src/fluxcp/cbmodel.py", "src/fluxcp/carbonbench.py", "src/fluxcp/locality.py",
                  "src/fluxcp/controls.py", "src/fluxcp/conformal.py", "src/fluxcp/property.py", "stages/05c_cb_test.py"]
    man = {"inputs_md5": {f"audit/{f}": cb.file_md5(audit / f) for f in ("sites.csv", "folds.csv", "vectors.csv", "clusters.csv", "manifest.json",
                                                                          "roles_1km.csv", "roles_10km.csv")},
           "fit_md5": {f"{tg}/fit_{f}.parquet": cb.file_md5(models_dir / tg / f"fit_{f}.parquet") for tg in ("GPP",) for f in cm.FIT_IDS},
           "fit_input_md5": metas["0"].get("input_md5"), "fit_code_md5": metas["0"]["code_md5"],
           "code_md5": {f: cb.file_md5(HERE / f) for f in code_files}, "versions": cm.versions(), "k6": k6,
           "settings": {"n_boot": n_boot, "n_perm": n_perm, "k3_rep": k3_rep, "n_jobs": n_jobs, "dry": dry, "skip_k1": skip_k1,
                        "allow_smoke": allow_smoke, "allow_no_s10": allow_no_s10},
           "started_utc": t_iso, "finished_utc": _now(), "seconds": round(time.time() - t_start, 1), "peak_rss_mb": round(cm.peak_rss_mb(), 1)}
    wjson(man, out / "manifest.json")
    summ["finished_utc"] = man["finished_utc"]
    wjson(summ, out / "summary.json")
    print(f"DONE out={out} verdict={summ['verdict']} seconds={time.time() - t_start:.0f}", flush=True)


if __name__ == "__main__":
    # explicit exit: after a parquet read, pyarrow's thread pool can hang in interpreter finalisation (see 03e_locality.py)
    import traceback
    try:
        main()
        _rc = 0
    except SystemExit as _e:
        if isinstance(_e.code, str):
            print(_e.code, file=sys.stderr)
            _rc = 1
        else:
            _rc = int(_e.code or 0)
    except BaseException:
        traceback.print_exc()
        _rc = 1
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(_rc)
