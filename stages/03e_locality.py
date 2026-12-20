"""Stage 03e: locality in TESSERA embedding space with the controls the 03d reviews named. No refit.
One (scenario, target) task per run. Arms: A8q and A8q_k10 (reproduced from stage 03c), A8qe / A8qc / A8qs (embedding, climate and
shuffled-embedding vectors, k=20), A8qr_d / A8qer_d (RLCP, one draw per test day, geographic and embedding space, Kish ESS 20),
and a floored-width uniform control G_wm for every arm. Seeds 0-4 for the two per-day arms in seeds.csv."""
import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from fluxcp import controls as ct  # noqa: E402
from fluxcp import evaluate as ev  # noqa: E402
from fluxcp import locality as lc  # noqa: E402

TASKS = ev.CELLS
ALPHA, SEED = 0.10, 0
CAVEAT = ("RLCP arms (A8qr_d, A8qer_d) are evaluated empirically, no guarantee claimed: per-day draws make the randomisation "
          "faithful per test point but grouped masses, a calibration-derived bandwidth, fold-fit vs full-fit scores, geographic "
          "shift and the fallback keep the theorem from carrying over.")
REPRO_ARMS = ["A8q", "A8q_k10"]
ARMS = lc.ALL_ARMS
CONTRAST_PAIRS = [(g, lc.WM_OF[g]) for g in lc.BASE_ARMS] + [("A8q", "A8qe"), ("A8qc", "A8qe"), ("A8qs", "A8qe"), ("A8qr_d", "A8qer_d")]


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def contrasts_with_geo(ps_all, cmap, n_boot, seed):
    """delta = second - first (as stage 03d); plus the E2 gain difference row. Cell statistics are paired."""
    from fluxcp import metrics as mt
    rows = []
    for a, b in CONTRAST_PAIRS:
        pa = ps_all[ps_all["arm"] == a].sort_values("site_id").reset_index(drop=True)
        pb = ps_all[ps_all["arm"] == b].sort_values("site_id").reset_index(drop=True)
        for col in ev.CONTRAST_COLS:
            d, lo, hi = mt.paired_site_bootstrap(pa, pb, col, n_boot=n_boot, seed=seed)
            _, glo, ghi = ct.cluster_bootstrap_paired(pa, pb, col, cmap, n_boot=n_boot, seed=seed)
            rows.append((a, b, col, d, lo, hi, glo, ghi))
        ca, cb = pa["coverage"].to_numpy(float), pb["coverage"].to_numpy(float)
        codes, _ = pd.factorize(pa["site_id"].map(cmap))
        site = lc.paired_cell_stats(ca, cb, None, n_boot, seed)
        geo = lc.paired_cell_stats(ca, cb, codes, n_boot, seed)
        for k in lc.CELL_STATS:
            rows.append((a, b, k, site[k][0], site[k][1], site[k][2], geo[k][1], geo[k][2]))
    d, lo, hi, glo, ghi = lc.gain_difference(ps_all, "A8qe", "A8qs", cmap, n_boot, seed)
    rows.append(("A8qe", "A8qs", "D_gain_diff", d, lo, hi, glo, ghi))
    return pd.DataFrame(rows, columns=["first", "second", "column", "delta", "ci_lo", "ci_hi", "ci_lo_geo", "ci_hi_geo"])


def main():
    t0 = _now()
    allow = os.environ.get("FC_ALLOW_DRY", "0") == "1"
    root = Path(os.environ.get("FC_ROOT", "."))
    daily = Path(os.environ.get("FC_DAILY", str(root / "data/daily")))
    emb_root = Path(os.environ.get("FC_EMB_ROOT", str(root / "data")))
    in_root = Path(os.environ.get("FC_IN_ROOT", str(root / ("runs/stage02_dry" if allow else "runs/stage02"))))
    out_root = Path(os.environ.get("FC_OUT_ROOT", str(root / ("runs/stage03e_dry" if allow else "runs/stage03e"))))
    n_boot = int(os.environ.get("FC_N_BOOT", "4000"))
    task = int(os.environ.get("FC_TASK", os.environ.get("SLURM_ARRAY_TASK_ID", "0")))
    scenario, target = TASKS[task]
    cell = f"{scenario}_{target}"
    in_dir, out_dir = in_root / cell, out_root / cell
    emb_dir = emb_root / f"daily_emb_{scenario}"

    man_in = json.loads((in_dir / "manifest.json").read_text())
    dry, fake = bool(man_in.get("dry")), bool(man_in.get("fake_quantile_models"))
    if (dry or fake) and not allow:
        sys.exit(f"REFUSE: input manifest {in_dir / 'manifest.json'} has dry={dry} fake_quantile_models={fake}; "
                 "set FC_ALLOW_DRY=1 to run on it (outputs then go to a dry directory)")
    print(f"== stage 03e preflight == task={task} cell={cell} in={in_dir} emb={emb_dir} out={out_dir} dry={dry} fake={fake} n_boot={n_boot}")
    print("CAVEAT " + CAVEAT)

    preds_path = in_dir / "preds.parquet"
    md5 = _md5(preds_path)
    preds = pd.read_parquet(preds_path)
    preds["fit"] = preds["fit"].astype(str)
    print(f"INPUT path={preds_path} mtime={time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(preds_path.stat().st_mtime))} "
          f"md5={md5} rows={len(preds)}")
    sites_all = pd.read_csv(daily / "sites.csv")
    preds = preds.merge(sites_all[["site_id", "igbp"]], on="site_id", how="left")
    assert preds["igbp"].notna().all(), "sites missing from sites.csv"
    calib = preds[preds["role"] == "calib"].reset_index(drop=True)
    test_full = preds[preds["role"] == "test"].reset_index(drop=True)
    assert len(calib) and len(test_full), "no calib or test rows"
    cal_sites = sorted(calib["site_id"].unique())
    test_sites = sorted(test_full["site_id"].unique())
    assert not set(cal_sites) & set(test_sites), "a tower is in both calibration and test"
    # the registered invariant: nothing below this line receives a test response; y is re-attached only for scoring
    test = test_full.drop(columns=["y"])
    lc.assert_no_response(test, what="test frame handed to the interval builders")

    # ---------------- tower vectors (no responses): TESSERA PCs from daily_emb, drivers from daily.parquet
    emb = pd.read_parquet(emb_dir / "daily.parquet", columns=["site_id"] + lc.PC_COLS)
    emb_man = json.loads((emb_dir / "manifest.json").read_text())
    missing_pairs = emb_man.get("stage04b", {}).get("missing_pairs", [])
    drivers = pd.read_parquet(daily / "daily.parquet", columns=["site_id"] + lc.DRIVER_COLS)
    vecs, einfo = lc.scenario_vectors(emb, missing_pairs, drivers, cal_sites)
    no_vec = {k: sorted(v.index[v.isna().any(axis=1)]) for k, v in vecs.items()}
    cal_no_vec = {k: [s for s in cal_sites if s in set(no_vec[k]) or s not in vecs[k].index] for k in vecs}
    test_no_vec = {k: [s for s in test_sites if s in set(no_vec[k]) or s not in vecs[k].index] for k in vecs}
    print(f"VECTORS E dim={vecs['E'].shape[1]} C dim={vecs['C'].shape[1]} towers={vecs['E'].shape[0]} valid_pairs={einfo['n_valid_pairs']} "
          f"calibration_without_vector={ {k: len(v) for k, v in cal_no_vec.items()} } "
          f"test_without_vector={ {k: v for k, v in test_no_vec.items()} }")

    t = time.time()
    iv, info, runs = lc.build_intervals(calib, test, sites_all, vecs, ALPHA, lc.SEEDS, 20)
    iv.insert(2, "y", test_full["y"].to_numpy())
    iv["igbp"] = test_full["igbp"].to_numpy()
    for arm in lc.BASE_ARMS:
        extra = ""
        if arm in lc.ARMS_RLCP:
            extra = f" h={info[arm]['h']:.4f} empty_days={info[arm]['n_empty_days']} fallback_days={info[arm]['n_fallback_days']} " \
                    f"site_equal_missing_vector_days={info[arm]['n_site_equal_missing_vector_days']}"
        elif arm in info and "n_fallback" in info[arm]:
            extra = f" fallback_towers={info[arm]['n_fallback']}"
        print(f"TIME {arm} cumulative={time.time() - t:.1f}s{extra}")

    # ---------------- width-matched controls (floored widths; c from test predictions and G's widths only)
    wm_info = lc.apply_width_matched(iv, test, lc.BASE_ARMS)
    for wm, w in wm_info.items():
        print(f"WIDTH_MATCH {wm} target={w['target_mean_width']:.9f} achieved={w['achieved_mean_width']:.9f} c={w['c']:.6f} "
              f"abs_err={w['abs_err']:.2e} collapsed_rows={w['n_collapsed_rows']}")

    # ---------------- seeds 0-4 for the per-day arms
    seeds = lc.seed_table(runs, test_full["y"].to_numpy(), test, ALPHA)

    # ---------------- tables
    ps_all = pd.concat([lc.per_site_arm_floored(iv, a, ALPHA) for a in ARMS], ignore_index=True)
    # REPRO arms exactly as 03c's own code scores them (signed widths), kept beside the floored tables for diagnosis
    repro_unfloored = pd.concat([ct.per_site_arm(iv.assign(**{f"lo_{a}": iv[f"raw_lo_{a}"], f"hi_{a}": iv[f"raw_hi_{a}"]}), a, ALPHA)
                                 for a in REPRO_ARMS], ignore_index=True)
    ps_all["arm"] = pd.Categorical(ps_all["arm"], ARMS, ordered=True)
    ps_all = ps_all.sort_values(["arm", "site_id"]).reset_index(drop=True)
    ps_all["arm"] = ps_all["arm"].astype(str)

    cmap = ct.geo_clusters(sites_all, test_sites, 50.0)
    n_clusters = len(set(cmap.values()))
    print(f"CLUSTERS test_sites={len(test_sites)} clusters_50km={n_clusters}")
    t = time.time()
    summ = lc.summary_with_geo(ps_all, ARMS, cmap, n_boot, SEED)
    contr = contrasts_with_geo(ps_all, cmap, n_boot, SEED)
    print(f"TIME bootstraps {time.time() - t:.1f}s")

    out_dir.mkdir(parents=True, exist_ok=True)
    iv.to_parquet(out_dir / "intervals.parquet", index=False)
    ps_all.to_csv(out_dir / "per_site.csv", index=False)
    repro_unfloored.to_csv(out_dir / "per_site_repro_unfloored.csv", index=False)
    summ.to_csv(out_dir / "summary.csv", index=False)
    contr.to_csv(out_dir / "contrasts.csv", index=False)
    seeds.to_csv(out_dir / "seeds.csv", index=False)
    pd.DataFrame({"site_id": list(cmap), "cluster": list(cmap.values())}).to_csv(out_dir / "clusters.csv", index=False)

    def clean(o):
        if isinstance(o, dict):
            return {str(k): clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [clean(v) for v in o]
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.bool_,)):
            return bool(o)
        return ev._fin(o) if isinstance(o, (float, np.floating)) else o

    n_floored = {a: int(iv[f"empty_{a}"].sum()) for a in ARMS}
    rl = {a: {k: v for k, v in info[a].items()} for a in lc.ARMS_RLCP}
    calib_json = {"caveat": CAVEAT, "no_test_response_in_inputs": "test frame passed to every builder has no response column "
                  "(asserted); vectors use drivers and TESSERA PCs only; width-matched constants use test predictions and G's widths",
                  "seed": SEED, "seeds": list(lc.SEEDS), "n_calibration_towers": len(cal_sites),
                  "h_by_arm": {a: rl[a]["h"] for a in rl},
                  "vectors": {"E": einfo, "calibration_without_vector": cal_no_vec, "test_without_vector": test_no_vec,
                              "calibration_zero_filled": info["_filled_calibration_towers"]},
                  "rlcp_per_day": {a: {k: rl[a][k] for k in ("h", "ess", "seed", "n_empty_days", "n_fallback_days",
                                                              "n_site_equal_missing_vector_days", "per_tower")} for a in rl},
                  "hcp_fallback": {a: {"n_fallback": info[a]["n_fallback"], "fallback_towers": info[a]["fallback_towers"],
                                       "missing_vector_towers": info[a].get("missing_vector_towers", [])}
                                   for a in list(lc.ARMS_GEO) + list(lc.ARMS_VEC)},
                  "n_empty_or_inverted_rows": n_floored, "width_matched": wm_info}
    (out_dir / "calib.json").write_text(json.dumps(clean(calib_json), indent=1))
    code_files = ["src/fluxcp/locality.py", "src/fluxcp/rlcp.py", "src/fluxcp/controls.py", "src/fluxcp/conformal.py",
                  "src/fluxcp/metrics.py", "src/fluxcp/evaluate.py", "stages/03e_locality.py"]
    man = {"scenario": scenario, "target": target, "caveat": CAVEAT, "input_preds": str(preds_path), "input_preds_md5": md5,
           "input_sites": str(daily / "sites.csv"), "input_sites_md5": _md5(daily / "sites.csv"),
           "input_emb_daily": str(emb_dir / "daily.parquet"), "input_emb_daily_md5": _md5(emb_dir / "daily.parquet"),
           "input_emb_manifest_md5": _md5(emb_dir / "manifest.json"),
           "input_drivers": str(daily / "daily.parquet"), "input_drivers_md5": _md5(daily / "daily.parquet"),
           "rows_per_role": {k: int(v) for k, v in preds.groupby("role").size().items()},
           "n_test_sites": len(test_sites), "n_clusters_50km": n_clusters, "n_calib_sites": len(cal_sites),
           "h_by_arm": {a: rl[a]["h"] for a in rl},
           "calibration_without_vector": cal_no_vec, "test_without_vector": test_no_vec,
           "empty_days": {a: rl[a]["n_empty_days"] for a in rl}, "fallback_days": {a: rl[a]["n_fallback_days"] for a in rl},
           "hcp_fallback_counts": {a: info[a]["n_fallback"] for a in list(lc.ARMS_GEO) + list(lc.ARMS_VEC)},
           "code_md5": {f: _md5(HERE.parent / f) for f in code_files},
           "alpha": ALPHA, "seed": SEED, "seeds": list(lc.SEEDS), "n_boot": n_boot, "radius_km": 50.0, "arms": ARMS,
           "dry": dry, "fake_quantile_models": fake, "started_utc": t0, "finished_utc": _now()}
    (out_dir / "manifest.json").write_text(json.dumps(clean(man), indent=1))

    for arm in ARMS:
        g = lambda m: ev.get(summ, arm, m)  # noqa: E731
        print(f"ARM {scenario} {target} {arm} cov_site={g('site_weighted_coverage'):.4f} deficit={g('mean_deficit'):.4f} "
              f"cov_p10={g('p10_site_coverage'):.4f} share_below80={g('share_sites_below'):.4f} width={g('mean_width'):.4f}")
    print(f"DONE {cell} out={out_dir}")


if __name__ == "__main__":
    # Exit explicitly: after a parquet read, pyarrow's thread pool can deadlock in interpreter finalisation on an error exit
    # (seen locally: the reader hung in ThreadPool::Shutdown after sys.exit("REPRO FAIL")). Flush, then os._exit with the code.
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
