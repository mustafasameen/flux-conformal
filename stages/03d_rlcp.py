"""Stage 03d: valid local weighting (RLCP) and width-matched allocation controls. No refit.
One (scenario, target) task per run. Arms: A4 A9 A8 A8q (reproduced exactly as 03b/03c), A8r A8qr (tower-level RLCP, ESS 20),
_e10/_e40 sensitivities, and the width-matched uniform controls A8_wm A8q_wm A8r_wm A8qr_wm. Seeds 0-19 for A8r/A8qr in seeds.csv."""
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
from fluxcp import metrics as mt  # noqa: E402
from fluxcp import rlcp  # noqa: E402

TASKS = ev.CELLS
ALPHA, SEED = 0.10, 0
CAVEAT = ("The RLCP guarantee is for exchangeable points; towers-as-groups with site-equal masses is an unproved "
          "combination (design note), so validity is checked empirically (E3) and by the simulation known answer.")
DELTA5 = ["US-Sne", "US-Snf", "US-Tw1", "US-Tw3", "US-Tw4"]
ESS_MAIN, ESS_SENS = 20, (10, 40)
N_SEEDS = 20
REPRO_ARMS = ["A4", "A9", "A8", "A8q"]
RLCP_ARMS = {"A8r": ("residual", ESS_MAIN), "A8qr": ("cqr_qrf", ESS_MAIN),
             "A8r_e10": ("residual", 10), "A8r_e40": ("residual", 40),
             "A8qr_e10": ("cqr_qrf", 10), "A8qr_e40": ("cqr_qrf", 40)}
WM_OF = {"A8": "A8_wm", "A8q": "A8q_wm", "A8r": "A8r_wm", "A8qr": "A8qr_wm"}
WM_SCORE = {"A8": "residual", "A8q": "cqr_qrf", "A8r": "residual", "A8qr": "cqr_qrf"}
ARMS = REPRO_ARMS + list(RLCP_ARMS) + list(WM_OF.values())
CONTRAST_PAIRS = [("A8", "A8_wm"), ("A8q", "A8q_wm"), ("A8r", "A8r_wm"), ("A8qr", "A8qr_wm"),
                  ("A4", "A8r"), ("A9", "A8qr"), ("A8", "A8r"), ("A8q", "A8qr")]
MEAN_STATS = {"site_weighted_coverage": "coverage", "mean_width": "mean_width", "interval_score": "interval_score",
              "mean_deficit": "deficit"}
CELL_STATS = {  # statistic of the vector of tower coverages (cell-level), vectorised over the last axis
    "mean_deficit": lambda c: np.maximum(0.0, 0.90 - c).mean(axis=-1),
    "p10_site_coverage": lambda c: np.percentile(c, 10, axis=-1),
    "share_below_080": lambda c: (c < 0.80).mean(axis=-1)}


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _deficit(p):
    return float(np.maximum(0.0, 0.90 - p["coverage"].to_numpy(float)).mean())


def summary_with_geo(ps_all, cmap, n_boot, seed):
    stats = dict(ev._STATS)
    stats["mean_deficit"] = _deficit
    rows = []
    for arm in ARMS:
        ps = ps_all[ps_all["arm"] == arm].reset_index(drop=True)
        ps = ps.assign(deficit=np.maximum(0.0, 0.90 - ps["coverage"].to_numpy(float)))
        for metric, fn in stats.items():
            est, lo, hi = mt.site_bootstrap(ps, fn, n_boot=n_boot, seed=seed)
            if metric in MEAN_STATS:
                _, glo, ghi = ct.cluster_bootstrap(ps, MEAN_STATS[metric], cmap, n_boot=n_boot, seed=seed)
            else:
                _, glo, ghi = ct.cluster_bootstrap_stat(ps, fn, cmap, n_boot=n_boot, seed=seed)
            rows.append((arm, metric, est, lo, hi, glo, ghi))
        rows.append((arm, "share_below_080", float(np.mean(ps["coverage"].to_numpy(float) < 0.80)), np.nan, np.nan, np.nan, np.nan))
        day = float(np.average(ps["coverage"], weights=ps["n_days"]))
        rows.append((arm, "day_pooled_coverage", day, np.nan, np.nan, np.nan, np.nan))
    s = pd.DataFrame(rows, columns=["arm", "metric", "estimate", "ci_lo", "ci_hi", "ci_lo_geo", "ci_hi_geo"])
    # share_below_080 duplicates share_sites_below (same 0.80 cut) and carries its CIs
    dup = s[s["metric"] == "share_sites_below"].set_index("arm")
    m = s["metric"] == "share_below_080"
    for col in ("ci_lo", "ci_hi", "ci_lo_geo", "ci_hi_geo"):
        s.loc[m, col] = s.loc[m, "arm"].map(dup[col]).to_numpy()
    return s


def paired_cell_stats(cov_a, cov_b, codes, n_boot, seed):
    """Paired bootstrap of stat(b) - stat(a) for each CELL_STATS entry. cov_*: tower coverages in the same site order.
    codes=None resamples towers; otherwise resamples clusters (drawn clusters contribute all their towers).
    One resample per replicate is shared by both arms and all statistics. Returns {stat: (delta, lo, hi)}."""
    n = len(cov_a)
    rng = np.random.default_rng(seed)
    out = {}
    if codes is None:
        idx = rng.integers(0, n, (n_boot, n))
        for k, fn in CELL_STATS.items():
            d = fn(cov_b[idx]) - fn(cov_a[idx])
            out[k] = (float(fn(cov_b) - fn(cov_a)), *map(float, np.percentile(d, [2.5, 97.5])))
        return out
    nc = int(codes.max()) + 1
    members = [np.nonzero(codes == c)[0] for c in range(nc)]
    idx = rng.integers(0, nc, (n_boot, nc))
    vals = {k: np.empty(n_boot) for k in CELL_STATS}
    for b in range(n_boot):
        sel = np.concatenate([members[c] for c in idx[b]])
        for k, fn in CELL_STATS.items():
            vals[k][b] = fn(cov_b[sel]) - fn(cov_a[sel])
    for k, fn in CELL_STATS.items():
        out[k] = (float(fn(cov_b) - fn(cov_a)), *map(float, np.percentile(vals[k], [2.5, 97.5])))
    return out


def contrasts_with_geo(ps_all, cmap, n_boot, seed):
    """delta = second - first. coverage/mean_width/interval_score as 03b; plus cell-level statistics (paired)."""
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
        site = paired_cell_stats(ca, cb, None, n_boot, seed)
        geo = paired_cell_stats(ca, cb, codes, n_boot, seed)
        for k in CELL_STATS:
            rows.append((a, b, k, site[k][0], site[k][1], site[k][2], geo[k][1], geo[k][2]))
    return pd.DataFrame(rows, columns=["first", "second", "column", "delta", "ci_lo", "ci_hi", "ci_lo_geo", "ci_hi_geo"])


def main():
    t0 = _now()
    allow = os.environ.get("FC_ALLOW_DRY", "0") == "1"
    root = Path(os.environ.get("FC_ROOT", "."))
    daily = Path(os.environ.get("FC_DAILY", str(root / "data/daily")))
    in_root = Path(os.environ.get("FC_IN_ROOT", str(root / ("runs/stage02_dry" if allow else "runs/stage02"))))
    out_root = Path(os.environ.get("FC_OUT_ROOT", str(root / ("runs/stage03d_dry" if allow else "runs/stage03d"))))
    n_boot = int(os.environ.get("FC_N_BOOT", "4000"))
    task = int(os.environ.get("FC_TASK", os.environ.get("SLURM_ARRAY_TASK_ID", "0")))
    scenario, target = TASKS[task]
    cell = f"{scenario}_{target}"
    in_dir, out_dir = in_root / cell, out_root / cell

    man_in = json.loads((in_dir / "manifest.json").read_text())
    dry, fake = bool(man_in.get("dry")), bool(man_in.get("fake_quantile_models"))
    if (dry or fake) and not allow:
        sys.exit(f"REFUSE: input manifest {in_dir / 'manifest.json'} has dry={dry} fake_quantile_models={fake}; "
                 "set FC_ALLOW_DRY=1 to run on it (outputs then go to a dry directory)")
    print(f"== stage 03d preflight == task={task} cell={cell} in={in_dir} out={out_dir} dry={dry} fake={fake} n_boot={n_boot}")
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
    test = preds[preds["role"] == "test"].reset_index(drop=True)
    assert len(calib) and len(test), "no calib or test rows"

    # ---------------- reproduced arms, built exactly as 03b/03c
    base, _ = ev.build_arms(calib, test, alpha=ALPHA)
    ps_base = ev.per_site_all(base, ALPHA)
    iv = base[["site_id", "date", "y", "igbp"]].copy()
    for a in ("A4", "A9"):
        iv[f"lo_{a}"], iv[f"hi_{a}"] = base[f"lo_{a}"], base[f"hi_{a}"]
    a8info = {}
    for arm in ("A8", "A8q"):
        sc_ = ct.A8_ARMS[arm][0]
        iv[f"lo_{arm}"], iv[f"hi_{arm}"], a8info[arm] = ct.geo_weighted_intervals(calib, test, sites_all, ALPHA, 20, sc_, mode="hcp")
        print(f"TIME {arm} k=20 score={sc_} fallback_towers={a8info[arm]['n_fallback']}/{a8info[arm]['n_towers']}")

    # ---------------- RLCP arms
    cal_sites = sorted(calib["site_id"].unique())
    coords = sites_all.drop_duplicates("site_id").set_index("site_id")
    xyz = rlcp.sphere_xyz(coords.loc[cal_sites, "tower_lat"].to_numpy(float), coords.loc[cal_sites, "tower_lon"].to_numpy(float))
    h_of = {e: rlcp.kish_bandwidth(xyz, e) for e in (ESS_MAIN,) + ESS_SENS}
    print("BANDWIDTH h_km by Kish ESS target " + " ".join(f"{e}:{h:.3f}" for e, h in h_of.items()) + f" n_nontest_towers={len(cal_sites)}")
    rinfo = {}
    for arm, (sc_, e) in RLCP_ARMS.items():
        t = time.time()
        iv[f"lo_{arm}"], iv[f"hi_{arm}"], rinfo[arm] = rlcp.rlcp_intervals(calib, test, sites_all, ALPHA, sc_, h_of[e], seed=SEED)
        w = np.array(list(rinfo[arm]["w_t"].values()))
        print(f"TIME {arm} {time.time() - t:.1f}s ess={e} h={h_of[e]:.3f} fallback_towers={rinfo[arm]['n_fallback']}/"
              f"{rinfo[arm]['n_towers']} w_t median={np.median(w):.4f} min={w.min():.4f} max={w.max():.4f}")

    # ---------------- width-matched controls: target = the geographic arm's site-weighted mean width
    ps_geo = {}
    for g in WM_OF:
        ps_geo[g] = (ps_base[ps_base["arm"] == g] if g in ("A4", "A9") else ct.per_site_arm(iv, g, ALPHA))
    wm_info = {}
    for g, wm in WM_OF.items():
        target_w = float(ct.per_site_arm(iv, g, ALPHA)["mean_width"].mean())
        iv[f"lo_{wm}"], iv[f"hi_{wm}"], c = rlcp.width_matched(test, target_w, WM_SCORE[g])
        got = float(ct.per_site_arm(iv, wm, ALPHA)["mean_width"].mean())
        wm_info[wm] = {"target_mean_width": target_w, "achieved_mean_width": got, "c": c, "abs_err": abs(got - target_w)}
        print(f"WIDTH_MATCH {wm} target={target_w:.9f} achieved={got:.9f} c={c:.6f} abs_err={abs(got - target_w):.2e}")
        assert abs(got - target_w) <= 1e-9, f"width match failed for {wm}"

    # ---------------- seeds 0-19 for A8r, A8qr
    seed_rows = []
    for arm in ("A8r", "A8qr"):
        sc_ = RLCP_ARMS[arm][0]
        for s in range(N_SEEDS):
            lo, hi, _ = rlcp.rlcp_intervals(calib, test, sites_all, ALPHA, sc_, h_of[ESS_MAIN], seed=s)
            tmp = test[["site_id", "y"]].copy()
            tmp["lo_x"], tmp["hi_x"] = lo, hi
            p = ct.per_site_arm(tmp, "x", ALPHA)
            d5 = p[p["site_id"].isin(DELTA5)]["coverage"]
            seed_rows.append((arm, s, float(p["coverage"].mean()), _deficit(p), float(d5.mean()) if len(d5) else np.nan, int(len(d5))))
    seeds = pd.DataFrame(seed_rows, columns=["arm", "seed", "site_weighted_coverage", "mean_deficit", "delta5_coverage", "n_delta5"])

    # ---------------- tables
    parts = [ps_base[ps_base["arm"].isin(["A4", "A9"])]]
    parts += [ct.per_site_arm(iv, a, ALPHA) for a in ARMS if a not in ("A4", "A9")]
    ps_all = pd.concat(parts, ignore_index=True)
    ps_all["arm"] = pd.Categorical(ps_all["arm"], ARMS, ordered=True)
    ps_all = ps_all.sort_values(["arm", "site_id"]).reset_index(drop=True)
    ps_all["arm"] = ps_all["arm"].astype(str)

    test_sites = sorted(test["site_id"].unique())
    cmap = ct.geo_clusters(sites_all, test_sites, 50.0)
    n_clusters = len(set(cmap.values()))
    print(f"CLUSTERS test_sites={len(test_sites)} clusters_50km={n_clusters}")
    t = time.time()
    summ = summary_with_geo(ps_all, cmap, n_boot, SEED)
    contr = contrasts_with_geo(ps_all, cmap, n_boot, SEED)
    print(f"TIME bootstraps {time.time() - t:.1f}s")

    out_dir.mkdir(parents=True, exist_ok=True)
    iv.to_parquet(out_dir / "intervals.parquet", index=False)
    ps_all.to_csv(out_dir / "per_site.csv", index=False)
    summ.to_csv(out_dir / "summary.csv", index=False)
    contr.to_csv(out_dir / "contrasts.csv", index=False)
    seeds.to_csv(out_dir / "seeds.csv", index=False)
    pd.DataFrame({"site_id": list(cmap), "cluster": list(cmap.values())}).to_csv(out_dir / "clusters.csv", index=False)

    def clean(o):
        if isinstance(o, dict):
            return {str(k): clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [clean(v) for v in o]
        return ev._fin(o) if isinstance(o, float) else o

    def wstats(info):
        w = np.array(list(info["w_t"].values()))
        return {"min": float(w.min()), "median": float(np.median(w)), "max": float(w.max())}
    calib_json = {"caveat": CAVEAT, "h_km_by_ess_target": {str(e): h for e, h in h_of.items()},
                  "bandwidth_tolerance": "bisection on log h, bracket relative width < 1e-12",
                  "n_nontest_towers": len(cal_sites), "seed": SEED,
                  "rlcp": {a: {"ess": RLCP_ARMS[a][1], "h": i["h"], "n_fallback": i["n_fallback"], "fallback_towers": i["fallback_towers"],
                               "w_t_stats": wstats(i), "w_t": i["w_t"], "U": i["U"], "q_by_tower": i["q_by_tower"]}
                           for a, i in rinfo.items()},
                  "a8_fallback": {a: {"n_fallback": i["n_fallback"], "fallback_towers": i["fallback_towers"]} for a, i in a8info.items()},
                  "width_matched": wm_info}
    (out_dir / "calib.json").write_text(json.dumps(clean(calib_json), indent=1))
    code_files = ["src/fluxcp/rlcp.py", "src/fluxcp/controls.py", "src/fluxcp/conformal.py", "src/fluxcp/metrics.py",
                  "src/fluxcp/evaluate.py", "stages/03d_rlcp.py"]
    man = {"scenario": scenario, "target": target, "caveat": CAVEAT, "input_preds": str(preds_path), "input_preds_md5": md5,
           "input_sites": str(daily / "sites.csv"), "input_sites_md5": _md5(daily / "sites.csv"),
           "rows_per_role": {k: int(v) for k, v in preds.groupby("role").size().items()},
           "n_test_sites": len(test_sites), "n_clusters_50km": n_clusters, "n_calib_sites": len(cal_sites),
           "h_km_by_ess_target": {str(e): h for e, h in h_of.items()},
           "rlcp_fallback_counts": {a: i["n_fallback"] for a, i in rinfo.items()},
           "a8_fallback_counts": {a: i["n_fallback"] for a, i in a8info.items()},
           "code_md5": {f: _md5(HERE.parent / f) for f in code_files},
           "alpha": ALPHA, "seed": SEED, "n_seeds": N_SEEDS, "n_boot": n_boot, "radius_km": 50.0, "arms": ARMS,
           "dry": dry, "fake_quantile_models": fake, "started_utc": t0, "finished_utc": _now()}
    (out_dir / "manifest.json").write_text(json.dumps(man, indent=1))

    for arm in ARMS:
        g = lambda m: ev.get(summ, arm, m)  # noqa: E731
        print(f"ARM {scenario} {target} {arm} cov_site={g('site_weighted_coverage'):.4f} deficit={g('mean_deficit'):.4f} "
              f"cov_p10={g('p10_site_coverage'):.4f} share_below80={g('share_sites_below'):.4f} width={g('mean_width'):.4f}")
    print(f"DONE {cell} out={out_dir}")


if __name__ == "__main__":
    main()
