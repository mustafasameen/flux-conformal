"""Stage 03b: validity controls from stored stage-02 predictions. No refit.
One (scenario, target) task per run: S4 S5 S9 (split per fold), C4 C9 (grouped CV+), A7, A0w, plus rebuilt A0 A1 A4 A5 A9.
Known answer first: A4/A9 site-weighted coverage must reproduce stage 03's summary.csv to 1e-9."""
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

TASKS = ev.CELLS
ALPHA, SEED = 0.10, 0
BASE_ARMS = ["A0", "A1", "A4", "A5", "A9"]
NEW_ARMS = ["S4", "S5", "S9", "B4", "B5", "B9", "C4", "C9", "A7", "A0w"] + list(ct.A8_ARMS)
ARMS = BASE_ARMS + NEW_ARMS
# (first, second): delta = second - first, as stage 03's contrast table. Spec names: A4-S4, A4-C4, A9-S9, A9-C9, A7-A4, A9-A1, A0w-A0.
CONTRAST_PAIRS = [("S4", "B4"), ("S9", "B9"), ("S5", "B5"), ("A4", "B4"), ("A9", "B9"), ("A4", "S4"), ("A4", "C4"), ("A9", "S9"), ("A9", "C9"), ("A4", "A7"), ("A1", "A9"), ("A0", "A0w"), ("A4", "A8"), ("A9", "A8q"),
                  ("A8u", "A8"), ("A8qu", "A8q"), ("A4", "A8g"), ("A9", "A8qg"), ("A4", "A8u"), ("A9", "A8qu")]
KNOWN_ARMS = ["A4", "A9"]
REFERENCES = ("A0", "A0w")
MEAN_STATS = {"site_weighted_coverage": "coverage", "mean_width": "mean_width", "interval_score": "interval_score"}


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def summary_with_geo(ps_all, cmap, n_boot, seed):
    rows = []
    for arm in ARMS:
        ps = ps_all[ps_all["arm"] == arm].reset_index(drop=True)
        for metric, fn in ev._STATS.items():
            est, lo, hi = mt.site_bootstrap(ps, fn, n_boot=n_boot, seed=seed)
            if metric in MEAN_STATS:
                _, glo, ghi = ct.cluster_bootstrap(ps, MEAN_STATS[metric], cmap, n_boot=n_boot, seed=seed)
            else:
                _, glo, ghi = ct.cluster_bootstrap_stat(ps, fn, cmap, n_boot=n_boot, seed=seed)
            rows.append((arm, metric, est, lo, hi, glo, ghi))
        day = float(np.average(ps["coverage"], weights=ps["n_days"]))
        rows.append((arm, "day_pooled_coverage", day, np.nan, np.nan, np.nan, np.nan))
    return pd.DataFrame(rows, columns=["arm", "metric", "estimate", "ci_lo", "ci_hi", "ci_lo_geo", "ci_hi_geo"])


def contrasts_with_geo(ps_all, cmap, n_boot, seed):
    rows = []
    for a, b in CONTRAST_PAIRS:
        pa, pb = ps_all[ps_all["arm"] == a], ps_all[ps_all["arm"] == b]
        for col in ev.CONTRAST_COLS:
            d, lo, hi = mt.paired_site_bootstrap(pa, pb, col, n_boot=n_boot, seed=seed)
            _, glo, ghi = ct.cluster_bootstrap_paired(pa, pb, col, cmap, n_boot=n_boot, seed=seed)
            rows.append((a, b, col, d, lo, hi, glo, ghi))
    return pd.DataFrame(rows, columns=["first", "second", "column", "delta", "ci_lo", "ci_hi", "ci_lo_geo", "ci_hi_geo"])


def red_line_table(summ):
    """For each reference in (A0, A0w) and every other arm: DEFECT if width >= ref's and coverage <= ref's."""
    rows = []
    for ref in ("A0", "A0w"):
        w0, c0 = ev.get(summ, ref, "mean_width"), ev.get(summ, ref, "site_weighted_coverage")
        for a in ARMS:
            if a in REFERENCES:  # the two uncalibrated references are not scored against each other
                continue
            w, c = ev.get(summ, a, "mean_width"), ev.get(summ, a, "site_weighted_coverage")
            rows.append((ref, a, w, c, w0, c0, bool(w >= w0 and c <= c0)))
    return pd.DataFrame(rows, columns=["reference", "arm", "mean_width", "coverage", "ref_mean_width",
                                       "ref_coverage", "defect"])


def main():
    t0 = _now()
    allow = os.environ.get("FC_ALLOW_DRY", "0") == "1"
    root = Path(os.environ.get("FC_ROOT", "."))
    daily = Path(os.environ.get("FC_DAILY", str(root / "data/daily")))
    in_root = Path(os.environ.get("FC_IN_ROOT", str(root / ("runs/stage02_dry" if allow else "runs/stage02"))))
    s3_root = Path(os.environ.get("FC_STAGE03_ROOT", str(root / ("runs/stage03_dry" if allow else "runs/stage03"))))
    out_root = Path(os.environ.get("FC_OUT_ROOT", str(root / ("runs/stage03b_dry" if allow else "runs/stage03b"))))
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
    print(f"== stage 03b preflight == task={task} cell={cell} in={in_dir} stage03={s3_root} out={out_dir} "
          f"dry={dry} fake={fake} n_boot={n_boot}")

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

    # ---------------- known answer first
    t = time.time()
    base, info = ev.build_arms(calib, test, alpha=ALPHA)
    ps_base = ev.per_site_all(base, ALPHA)
    s3 = pd.read_csv(s3_root / cell / "summary.csv")
    known = {}
    for arm in KNOWN_ARMS:
        mine = float(ps_base.loc[ps_base["arm"] == arm, "coverage"].mean())
        ref = ev.get(s3, arm, "site_weighted_coverage")
        known[arm] = {"rebuilt": mine, "stage03": ref, "abs_diff": abs(mine - ref)}
        print(f"KNOWN_ANSWER {cell} {arm} rebuilt={mine:.12f} stage03={ref:.12f} absdiff={abs(mine - ref):.3e}")
    if any(v["abs_diff"] > 1e-9 for v in known.values()):
        print(f"FAIL known answer: A4/A9 coverage does not reproduce stage 03 for {cell}")
        sys.exit(1)
    print(f"PASS known answer {cell} ({time.time() - t:.1f}s)")

    # ---------------- new arms
    iv = base[["site_id", "date", "y", "igbp"]].copy()
    for a in BASE_ARMS:
        iv[f"lo_{a}"], iv[f"hi_{a}"] = base[f"lo_{a}"], base[f"hi_{a}"]

    t = time.time()
    sdf, sq = ct.split_per_fold(preds, sites_all, ALPHA)
    print(f"TIME S4 S5 S9 {time.time() - t:.1f}s folds={sdf['fold'].nunique()} rows={len(sdf)}")
    bdf = ct.bridge_per_fold(preds, sq)
    print(f"BRIDGE B4 B5 B9 folds={bdf['fold'].nunique()} rows={len(bdf)}")

    t = time.time()
    cv = ct.cvplus(preds, sites_all, ALPHA)
    assert (cv["site_id"].to_numpy() == iv["site_id"].to_numpy()).all()
    assert (cv["date"].to_numpy() == iv["date"].to_numpy()).all()
    for a in ("C4", "C9"):
        iv[f"lo_{a}"], iv[f"hi_{a}"] = cv[f"lo_{a}"].to_numpy(), cv[f"hi_{a}"].to_numpy()
    print(f"TIME C4 C9 {time.time() - t:.1f}s inf_C4={int((~np.isfinite(cv[['lo_C4', 'hi_C4']].to_numpy())).sum())} "
          f"inf_C9={int((~np.isfinite(cv[['lo_C9', 'hi_C9']].to_numpy())).sum())}")

    t = time.time()
    iv["lo_A7"], iv["hi_A7"], a7info = ct.a7_intervals(calib, test, ALPHA)
    print(f"TIME A7 {time.time() - t:.1f}s q={a7info['q']:.4f} floor={a7info['floor']:.4g}")
    t = time.time()
    iv["lo_A0w"], iv["hi_A0w"], a0winfo = ct.a0w_intervals(calib, test)
    print(f"TIME A0w {time.time() - t:.1f}s {a0winfo}")

    a8info = {}
    for arm, spec in ct.A8_ARMS.items():
        sc_, k_ = spec[:2]
        mode_ = spec[2] if len(spec) > 2 else "hcp"
        t = time.time()
        iv[f"lo_{arm}"], iv[f"hi_{arm}"], a8info[arm] = ct.geo_weighted_intervals(calib, test, sites_all, ALPHA, k_, sc_,
                                                                                    mode=mode_)
        print(f"TIME {arm} {time.time() - t:.1f}s k={k_} score={sc_} mode={mode_} fallback_towers={a8info[arm]['n_fallback']}"
              f"/{a8info[arm]['n_towers']} {a8info[arm]['fallback_towers']}")

    # ---------------- tables
    parts = [ps_base[ps_base["arm"].isin(BASE_ARMS)]]
    parts += [ct.per_site_folds(sdf, a, ALPHA) for a in ("S4", "S5", "S9")]
    parts += [ct.per_site_folds(bdf, a, ALPHA) for a in ("B4", "B5", "B9")]
    parts += [ct.per_site_arm(iv, a, ALPHA) for a in ["C4", "C9", "A7", "A0w"] + list(ct.A8_ARMS)]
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
    red = red_line_table(summ)

    out_dir.mkdir(parents=True, exist_ok=True)
    iv.to_parquet(out_dir / "intervals.parquet", index=False)
    sdf.to_parquet(out_dir / "intervals_split_per_fold.parquet", index=False)
    bdf.to_parquet(out_dir / "intervals_bridge_per_fold.parquet", index=False)
    ps_all.to_csv(out_dir / "per_site.csv", index=False)
    summ.to_csv(out_dir / "summary.csv", index=False)
    contr.to_csv(out_dir / "contrasts.csv", index=False)
    red.to_csv(out_dir / "red_line.csv", index=False)
    pd.DataFrame({"site_id": list(cmap), "cluster": list(cmap.values())}).to_csv(out_dir / "clusters.csv", index=False)

    def clean(o):
        if isinstance(o, dict):
            return {k: clean(v) for k, v in o.items()}
        return ev._fin(o) if isinstance(o, float) else o
    (out_dir / "calib.json").write_text(json.dumps(clean({"split_per_fold_q": sq, "a7": a7info, "a0w": a0winfo, "a8": a8info,
                                                          "known_answer": known}), indent=1))
    man = {
        "scenario": scenario, "target": target, "input_preds": str(preds_path), "input_preds_md5": md5,
        "input_sites": str(daily / "sites.csv"), "stage03_summary": str(s3_root / cell / "summary.csv"),
        "rows_per_role": {k: int(v) for k, v in preds.groupby("role").size().items()},
        "rows_per_role_fit": {f"{r}|{f}": int(n) for (r, f), n in preds.groupby(["role", "fit"]).size().items()},
        "n_folds": int(calib["fit"].nunique()), "n_test_sites": len(test_sites), "n_clusters_50km": n_clusters,
        "n_calib_sites": int(calib["site_id"].nunique()), "known_answer": known,
        "a8_fallback_counts": {a: i["n_fallback"] for a, i in a8info.items()},
        "a8_fallback_towers": {a: i["fallback_towers"] for a, i in a8info.items()},
        "a8_b_km_by_k": {str(i["k_nn"]): i["b_km"] for a, i in a8info.items()},
        "code_sha256": {"src/fluxcp/controls.py": _sha(HERE.parent / "src/fluxcp/controls.py"),
                        "stages/03b_controls.py": _sha(__file__)},
        "alpha": ALPHA, "seed": SEED, "n_boot": n_boot, "radius_km": 50.0, "arms": ARMS,
        "dry": dry, "fake_quantile_models": fake, "started_utc": t0, "finished_utc": _now()}
    (out_dir / "manifest.json").write_text(json.dumps(man, indent=1))

    for arm in ARMS:
        g = lambda m: ev.get(summ, arm, m)  # noqa: E731
        print(f"ARM {scenario} {target} {arm} cov_site={g('site_weighted_coverage'):.4f} "
              f"cov_p10={g('p10_site_coverage'):.4f} share_below80={g('share_sites_below'):.4f} "
              f"width={g('mean_width'):.4f} rel_width={g('mean_rel_width'):.4f}")
    print(f"RED_LINE defects={int(red['defect'].sum())} of {len(red)}")
    print(f"DONE {cell} out={out_dir}")


if __name__ == "__main__":
    main()
