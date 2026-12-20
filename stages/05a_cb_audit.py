"""Stage 05a: CarbonBench data audit for the independent-tower test. Reads no flux value into any output.

Env: FC_ROOT, FC_CB_DIR (default $FC_ROOT/data/carbonbench), FC_OUT_ROOT (default runs/stage05a_cb_audit),
     FC_K3B_REP (500), FC_K3B_BOOT (4000), FC_CB_NOPINS=1 (fixture runs only: skip the sha256/size/row-count pins).
Exit 0 when the audit completes (K4 DIFF is reported, not gated); exit 1 if a check fails (sha, schema, flux column,
K3b and K3c both outside the band at the registered 500 x 4000 settings; smaller settings are smoke runs and are not gated).
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "src"))
from fluxcp import carbonbench as cb  # noqa: E402
from fluxcp import controls as ct  # noqa: E402

ROOT = Path(os.environ.get("FC_ROOT", HERE))
CB = Path(os.environ.get("FC_CB_DIR", ROOT / "data" / "carbonbench"))
OUT = Path(os.environ.get("FC_OUT_ROOT", "runs/stage05a_cb_audit"))
OUT = OUT if OUT.is_absolute() else ROOT / OUT
REP = int(os.environ.get("FC_K3B_REP", "500"))
BOOT = int(os.environ.get("FC_K3B_BOOT", "4000"))
NOPINS = os.environ.get("FC_CB_NOPINS", "0") == "1"
SMOKE = REP < 500 or BOOT < 4000
CELLS = ["spatial_GPP", "TA40_GPP"]
FLUX_RE = re.compile("(" + "|".join(cb.CB_FLUX_COLS) + ")(?!_QC)")
OUTPUTS = []


def die(msg):
    print("FAIL", msg, flush=True)
    sys.exit(1)


def check(name, ok, detail=""):
    print(("PASS " if ok else "FAIL ") + name + (" " + str(detail) if detail != "" else ""), flush=True)
    if not ok:
        sys.exit(1)


def _no_flux_keys(o, what):
    if isinstance(o, dict):
        for k, v in o.items():
            assert k not in cb.CB_FLUX_COLS, f"{what} has flux key {k}"
            _no_flux_keys(v, what)
    elif isinstance(o, (list, tuple)):
        for v in o:
            _no_flux_keys(v, what)


def wcsv(df, name):
    cb.assert_no_flux(df, name)
    df.to_csv(OUT / name, index=False, float_format="%.12g")
    OUTPUTS.append(name)


def wjson(obj, name):
    _no_flux_keys(obj, name)
    with open(OUT / name, "w") as f:
        json.dump(obj, f, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    OUTPUTS.append(name)


def wtext(txt, name):
    assert not FLUX_RE.search(txt), f"{name} mentions a flux column"
    (OUT / name).write_text(txt)
    OUTPUTS.append(name)


def nrows(p):
    p = Path(p)
    if p.suffix == ".parquet":
        return pq.ParquetFile(p).metadata.num_rows
    if p.suffix == ".json":
        return len(json.load(open(p)))
    return sum(1 for _ in open(p)) - 1


def status(ours, ref):
    return "MATCH" if ours == ref else "DIFF"


def main():
    t0 = time.time()
    if (OUT / "read.txt").exists():
        die(f"{OUT / 'read.txt'} exists; refusing to overwrite")
    OUT.mkdir(parents=True, exist_ok=True)
    inputs = {"targets": CB / "target_fluxes_v2.parquet", "modis": CB / "MOD09GA.parquet",
              "era5_minimal": CB / "era5_minimal.parquet", "koppen": CB / "koppen_sites.json",
              "koppen_short": CB / "koppen_sites_short.json", "feature_sets": CB / "feature_sets.json",
              "sites_csv": ROOT / "data" / "daily" / "sites.csv"}
    for c in CELLS:
        inputs[f"per_tower_{c}"] = ROOT / "runs" / "stage03f_A" / c / "per_tower.csv"
    print(f"ARTIFACT BANNER root={ROOT} cb_dir={CB} out={OUT} k3b_rep={REP} k3b_boot={BOOT} smoke={SMOKE} nopins={NOPINS}",
          flush=True)
    meta = {}
    for k, p in inputs.items():
        if not p.exists():
            die(f"missing input {p}")
        size, md5, sha = cb.file_hashes(p)
        meta[k] = {"path": str(p), "size": size, "md5": md5, "sha256": sha, "rows": nrows(p)}
        print(f"  INPUT {k}: {p} size={size} md5={md5} rows={meta[k]['rows']}", flush=True)

    # ---- checks on the inputs
    if not NOPINS:
        for key, fname in (("targets", "target_fluxes_v2.parquet"), ("modis", "MOD09GA.parquet")):
            want_sha, want_size = cb.PINS[fname]
            check(f"sha256+size {fname}", meta[key]["sha256"] == want_sha and meta[key]["size"] == want_size)
        for key, fname in (("koppen", "koppen_sites.json"), ("koppen_short", "koppen_sites_short.json"),
                           ("feature_sets", "feature_sets.json")):
            check(f"size {fname}", meta[key]["size"] == cb.JSON_SIZES[fname])
        check("era5_minimal rows", meta["era5_minimal"]["rows"] == cb.ERA5_ROWS, meta["era5_minimal"]["rows"])
        fm = CB / "fetch_manifest.json"
        if fm.exists():
            rec = json.load(open(fm)).get("files", {})
            for key, fname in (("targets", "target_fluxes_v2.parquet"), ("modis", "MOD09GA.parquet")):
                if fname in rec:
                    check(f"fetch_manifest md5 {fname}", rec[fname]["md5"] == meta[key]["md5"])
    try:
        cb.check_feature_sets(inputs["feature_sets"])
    except cb.CheckFailed as e:
        die(str(e))
    print("PASS feature_sets minimal == the six registered columns")
    names = {k: set(pq.read_schema(inputs[k]).names) for k in ("targets", "modis", "era5_minimal")}
    check("schema targets", {"TIMESTAMP", "site", "lat", "lon", "IGBP", cb.QC_COL, *cb.CB_FLUX_COLS} <= names["targets"])
    check("schema modis", {"site", "date", *cb.MODIS_COLS} <= names["modis"])
    check("schema era5_minimal", {"site", "date", *cb.ERA5_MINIMAL} <= names["era5_minimal"])

    # ---- load, join (official filters)
    koppen = json.load(open(inputs["koppen"]))
    koppen_short = json.load(open(inputs["koppen_short"]))
    targets, c_load = cb.load_targets_official(inputs["targets"], koppen, koppen_short)
    modis, era = cb.load_features_official(inputs["modis"], inputs["era5_minimal"])
    joined, c_join = cb.join_complete(targets, modis, era)
    cb.assert_no_flux(joined, "joined")
    print(f"loaded: targets {len(targets)} rows, modis {len(modis)}, era {len(era)}, complete {c_join['complete_rows']}", flush=True)

    # ---- K4 table
    k4 = []

    def add(item, ours, ref, ref_name):
        k4.append({"item": item, "ours": int(ours), "reference": ref_name, "reference_value": int(ref),
                   "status": status(int(ours), int(ref)), "difference": int(ours) - int(ref)})

    add("sites after load_targets", c_load["after_load_sites"], cb.PAPER["sites"], "paper")
    add("days after load_targets", c_load["after_load_rows"], cb.PAPER["days"], "paper")
    add("QC=1 days after load_targets", c_load["qc1_after_load_rows"], cb.PAPER["qc1"], "paper")
    add("sites after complete-predictor join", c_join["complete_sites"], cb.PAPER["sites"], "paper")
    add("days after complete-predictor join", c_join["complete_rows"], cb.PAPER["days"], "paper")
    add("QC=1 days after complete-predictor join", c_join["qc1_complete_rows"], cb.PAPER["qc1"], "paper")
    add("raw sites", c_load["raw_sites"], cb.README["sites"], "README")
    add("raw days", c_load["raw_rows"], cb.README["days"], "README")
    add("days from 2000-02-24 (before dropna)", c_load["after_date_rows"], cb.README["days"], "README")

    # ---- per-site table and roles
    ps = cb.per_site_table(joined)
    ft = pd.read_csv(inputs["sites_csv"])[["site_id", "tower_lat", "tower_lon"]]
    roles = {r: cb.assign_roles(ps, ft, r) for r in (5.0, 1.0, 10.0)}
    r5 = roles[5.0]
    cal = r5[r5["role"] == "calibration"]
    tst = r5[r5["role"] == "test"]
    K_cal, n_test = len(cal), len(tst)
    check("calibration towers non-empty", K_cal > 0, K_cal)
    check("test towers non-empty", n_test > 0, n_test)
    k = cb.k_rule(K_cal)
    n_ft_in_cb = int(ps["site"].isin(set(ft["site_id"])).sum())
    counts = {"load": c_load, "join": c_join, "K4": k4, "n_sites_in_per_site_table": len(ps),
              "n_eligible": int(ps["eligible"].sum()), "n_ft_ids_present_in_carbonbench": n_ft_in_cb,
              "K_cal": K_cal, "n_test": n_test,
              "n_candidates": int(r5["role"].isin(["test", "excluded"]).sum()),
              "n_excluded_5km": int((r5["role"] == "excluded").sum()),
              "n_test_1km": int((roles[1.0]["role"] == "test").sum()), "n_test_10km": int((roles[10.0]["role"] == "test").sum()),
              "k": k, "k_rule": "int(round(20 * K_cal / 167))"}
    wjson(counts, "counts.json")
    for row in k4:
        print(f"K4 {row['status']:5s} {row['item']}: ours {row['ours']:,} vs {row['reference']} {row['reference_value']:,}", flush=True)

    # ---- QC by network
    g = targets.groupby("network")[cb.QC_COL]
    qcn = pd.DataFrame({"n_rows": g.size(), "share_qc_eq_1": g.apply(lambda s: float((s == 1.0).mean())),
                        "share_qc_ge_05": g.apply(lambda s: float((s >= 0.5).mean())),
                        "n_distinct_qc_values": g.nunique(),
                        "qc_values": g.apply(lambda s: " ".join(f"{v:.4g}" for v in sorted(s.unique())[:12]))}).reset_index()
    wcsv(qcn, "qc_by_network.csv")

    # ---- sites, test pairs, S9 lists
    sites_out = r5.rename(columns={"site": "site"}).copy()
    wcsv(sites_out, "sites.csv")
    pairs = cb.pairs_within(r5, 5.0)
    wcsv(pairs, "test_pairs_5km.csv")
    keep = ["site", "role", "reason", "nearest_ft_id", "nearest_ft_km", "nearest_cal_id", "nearest_cal_km"]
    for r, name in ((1.0, "roles_1km.csv"), (10.0, "roles_10km.csv")):
        d = roles[r]
        wcsv(d.loc[d["role"] != "ineligible", keep].reset_index(drop=True), name)

    # ---- folds, vectors
    # the official code keeps the Koppen main class (A-E) in "Koppen" and the full code (e.g. Cfb) in "Koppen_short"
    kv = sorted(cal["Koppen"].astype(str).unique())
    check("Koppen column holds main classes A-E", set(kv) <= set("ABCDE"), kv)
    folds = cb.koppen_folds(cal[["site", "Koppen"]], n_folds=10, seed=0)
    wcsv(folds, "folds.csv")
    raw, z = cb.tower_vectors(joined, r5)
    n_fill = int(raw.isna().any(axis=1).sum())
    check("zero-filled or missing vectors == 0", n_fill == 0, n_fill)
    role_of = dict(zip(r5["site"], r5["role"]))
    vec = pd.concat([raw.add_prefix("raw_"), z.add_prefix("z_")], axis=1)
    vec.insert(0, "role", [role_of[s] for s in vec.index])
    vec = vec.rename_axis("site").reset_index()
    wcsv(vec, "vectors.csv")
    del joined, targets, modis, era

    # ---- days per tower by role
    qrows = []
    for role, d in r5.groupby("role"):
        for measure in ("n_complete", "n_qc1"):
            a = d[measure].to_numpy(float)
            q = np.percentile(a, [0, 10, 25, 50, 75, 90, 100])
            qrows.append((role, measure, len(a), *q, int((a < 100).sum())))
    wcsv(pd.DataFrame(qrows, columns=["role", "measure", "n_towers", "min", "p10", "p25", "p50", "p75", "p90", "max", "n_lt_100"]),
         "days_quantiles.csv")

    # ---- 50-km clusters of the test towers
    tf = tst[["site", "lat", "lon"]].rename(columns={"site": "site_id", "lat": "tower_lat", "lon": "tower_lon"})
    cmap = ct.geo_clusters(tf, tf["site_id"].tolist(), 50.0)
    cl = pd.DataFrame({"site_id": list(cmap), "cluster": list(cmap.values())})
    cl["cluster_size"] = cl.groupby("cluster")["site_id"].transform("size")
    wcsv(cl.sort_values(["cluster", "site_id"]).reset_index(drop=True), "clusters.csv")
    n_clusters = int(cl["cluster"].nunique())

    # ---- K3b / K3c
    k3 = {"n_target": n_test, "n_rep": REP, "n_boot": BOOT, "smoke_not_gated": SMOKE, "cells": {}}
    for c in CELLS:
        ids, v, codes = cb.k3b_inputs(inputs[f"per_tower_{c}"], ft, "C_k20", 50.0)
        res = cb.k3b_size(v, codes, n_test, n_rep=REP, n_boot=BOOT, seed=1)
        res.update({"n_towers_03f": len(ids), "n_clusters_03f": int(codes.max()) + 1, "mean_contrast": float(v.mean())})
        k3["cells"][c] = res
        print(f"K3b {c}: percentile {res['rej_percentile']:.3f} studentized {res['rej_studentized']:.3f} "
              f"(band {cb.K3B_BAND}, n_rep {REP}, n_boot {BOOT})", flush=True)
    verdict = cb.k3_verdict(k3["cells"])
    k3["verdict"] = verdict
    wjson(k3, "k3b.json")

    # ---- power
    pw = cb.power_table(n_test)
    wcsv(pw, "power.csv")

    # ---- K6 pre-commitment md5
    def md5s(s):
        return hashlib.md5(s.encode()).hexdigest()

    k6 = {"calibration_list_md5": md5s("\n".join(sorted(cal["site"])) + "\n"),
          "test_list_md5": md5s("\n".join(sorted(tst["site"])) + "\n"),
          "folds_md5": cb.file_md5(OUT / "folds.csv"), "vectors_md5": cb.file_md5(OUT / "vectors.csv"),
          "k": k, "k_md5": md5s(str(k)), "K_cal": K_cal, "n_test": n_test}

    # ---- read.txt
    ok_k4 = all(r["status"] == "MATCH" for r in k4)
    pwr = pw[pw["cell"] == "spatial"].set_index("anchor")["power"]
    pwt = pw[pw["cell"] == "TA40"].set_index("anchor")["power"]
    mde = pw.dropna(subset=["mde80"])["mde80"]
    fold_sizes = folds["fold"].value_counts().sort_index().tolist()
    L = ["Stage 05a CarbonBench audit. Reads no flux value.",
         f"settings: k3b_rep={REP} k3b_boot={BOOT} smoke={SMOKE}", "",
         "K4 loader counts (reported, not gated): " + ("all MATCH" if ok_k4 else "at least one DIFF")]
    L += [f"  {r['status']:5s} {r['item']}: ours {r['ours']:,}; {r['reference']} {r['reference_value']:,}; diff {r['difference']:+,}"
          for r in k4]
    L += ["", f"sites in per-site table {len(ps)}; eligible (>= 30 QC=1 days with complete predictors) {counts['n_eligible']}; "
              f"FLUXtrapolation ids present {n_ft_in_cb}",
          f"calibration towers K_cal = {K_cal}; test towers (> 5 km) = {n_test}; excluded candidates = {counts['n_excluded_5km']}; "
          f"test towers at 1 km / 10 km = {counts['n_test_1km']} / {counts['n_test_10km']}",
          f"test pairs within 5 km: {len(pairs)}; 50-km clusters of the test towers: {n_clusters}",
          f"k = round(20 x {K_cal} / 167) = {k}; folds sizes {fold_sizes}; vectors missing {n_fill}", "",
          "days per tower (complete predictors, any QC), median by role: " +
          "; ".join(f"{r.role} {r.p50:.0f} (n<100: {r.n_lt_100})" for r in
                    pd.DataFrame(qrows, columns=["role", "measure", "n", "min", "p10", "p25", "p50", "p75", "p90", "max",
                                                 "n_lt_100"]).query("measure == 'n_complete'").itertuples()),
          "", "K3b / K3c at the test-tower count (band 0.031 to 0.069)" + (" [SMOKE settings, not gated]" if SMOKE else "") + ":"]
    for c, r in k3["cells"].items():
        L.append(f"  {c}: percentile {r['rej_percentile']:.3f} (in band {r['in_band_percentile']}); "
                 f"studentized {r['rej_studentized']:.3f} (in band {r['in_band_studentized']})")
    L += [f"  verdict: {verdict}" + (" (smoke settings, not gated)" if SMOKE else ""), "",
          f"power at n = {n_test} (one-sided 0.05, condition (a) only), spatial / TA40: "
          f"03f effect {pwr['03f_effect']:.2f} / {pwt['03f_effect']:.2f}; without ES-LJu {pwr['03f_without_ES-LJu']:.2f} / "
          f"{pwt['03f_without_ES-LJu']:.2f}; half effect {pwr['half_03f_effect']:.2f} / {pwt['half_03f_effect']:.2f}; "
          f"03e {pwr['03e_held_out']:.2f} / {pwt['03e_held_out']:.2f}; MDE80 {mde.min():.4f} to {mde.max():.4f}", "",
          "K6 pre-commitment md5:"] + [f"  {a}: {b}" for a, b in k6.items()] + ["",
          "The next step (registering the confirmatory test) follows only after this read.",
          f"runtime {time.time() - t0:.0f} s"]
    wtext("\n".join(L) + "\n", "read.txt")

    # ---- manifest (md5 of every input and every output)
    outs = {n: {"md5": cb.file_md5(OUT / n), "size": (OUT / n).stat().st_size} for n in sorted(set(OUTPUTS))}
    wjson({"inputs": meta, "outputs": outs, "K6": k6, "k3b_verdict": verdict, "smoke": SMOKE,
           "pin": {"repo": cb.REPO, "revision": cb.REVISION}}, "manifest.json")
    print("K6", json.dumps(k6), flush=True)
    print((OUT / "read.txt").read_text(), flush=True)
    if verdict == "FAIL_RETURN_TO_PI" and not SMOKE:
        die("K3b and K3c both outside the band: the design returns to the PI before any score exists")
    print("PASS audit complete", flush=True)


if __name__ == "__main__":
    main()
