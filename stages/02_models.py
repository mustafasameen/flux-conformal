"""Stage 02: point/quantile models, 10 site-grouped fold fits + 1 full fit per (scenario, target) task."""
import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

ROOT_SRC = Path(__file__).resolve().parent.parent / "src"
sys.path.insert(0, str(ROOT_SRC))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from fluxcp import models  # noqa: E402

TASKS = [("spatial", "GPP"), ("spatial", "ET"), ("TA40", "GPP"), ("TA40", "ET")]


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _version(pkg):
    try:
        return metadata.version(pkg)
    except metadata.PackageNotFoundError:
        return "absent"


def main():
    t0 = _now()
    root = Path(os.environ.get("FC_ROOT", "."))
    dry = os.environ.get("FC_DRY", "0") == "1"
    daily_dir = Path(os.environ.get("FC_DAILY", str(root / "data/daily")))
    out_root = Path(os.environ.get("FC_OUT_ROOT", str(root / ("runs/stage02_dry" if dry else "runs/stage02"))))
    cfg_path = Path(os.environ.get("FC_CONFIG", str(root / "configs/stage02.yaml")))
    n_jobs = int(os.environ.get("FC_N_THREADS", os.environ.get("SLURM_CPUS_PER_TASK", "4")))
    task = int(os.environ.get("FC_TASK", os.environ.get("SLURM_ARRAY_TASK_ID", "0")))
    scenario, target = TASKS[task]

    cfg = models.load_config(cfg_path, dry=dry)
    cfg_sha = models.config_sha256(cfg)
    manifest_in = json.loads((daily_dir / "manifest.json").read_text())
    # the fit cache is keyed on config + models.py + the daily tables, so a data change invalidates it
    data_sha = hashlib.sha256((daily_dir / "daily.parquet").read_bytes()
                              + (daily_dir / "manifest.json").read_bytes()).hexdigest()
    sha = hashlib.sha256(f"{cfg_sha}|{models.code_sha256()}|{data_sha}".encode()).hexdigest()
    daily = pd.read_parquet(daily_dir / "daily.parquet")
    sites = pd.read_csv(daily_dir / "sites.csv")
    features = models.select_features(manifest_in["feature_columns"], list(daily.columns))

    print("== stage 02 preflight ==")
    print(f"root={root}\ndaily={daily_dir}\nout_root={out_root}\nconfig={cfg_path}\ntask={task} scenario={scenario} "
          f"target={target}\nn_threads={n_jobs} dry={dry} folds={cfg['folds']} config_sha256={cfg_sha} "
          f"daily_sha256={data_sha} cache_key={sha}")
    print(f"n_features={len(features)} features={features}")
    if models.fake_quantile_models_on():
        print("FAKE_QUANTILE_MODELS=1 (TEST ONLY: LightGBM and QRF replaced by sklearn stand-ins)")

    rows = daily[daily["valid_" + target].astype(bool)].copy()
    rows = rows.rename(columns={target: "y"})
    assert rows["y"].notna().all(), "valid rows with NaN target"
    X_all = rows[features].to_numpy(dtype=np.float32)
    n_bad = int((~np.isfinite(X_all)).any(axis=1).sum())
    assert n_bad == 0, f"{n_bad} rows with non-finite features (the benchmark asserts none)"
    split_col, _ = models.SCENARIO_COLS[scenario]
    assert set(sites[split_col]) <= {"train", "val", "test"}
    print(f"valid_{target} rows={len(rows)} sites={rows['site_id'].nunique()}")

    out_dir = out_root / f"{scenario}_{target}"
    out_dir.mkdir(parents=True, exist_ok=True)
    plan = models.fold_plan(sites, scenario, folds=cfg["folds"])
    site_arr = rows["site_id"].to_numpy()
    seconds = {}
    clim_sq, xgb_sq, n_oof = 0.0, 0.0, 0
    lgb_cross, qrf_cross, n_cross = 0, 0, 0
    parts = []

    for p in plan:
        fit = p["fit"]
        m_tr = np.isin(site_arr, p["train_sites"])
        m_ca = np.isin(site_arr, p["calib_sites"])
        m_te = np.isin(site_arr, p["test_sites"])
        # leakage assertions on the actual rows used
        tr_sites = set(site_arr[m_tr])
        assert not (tr_sites & set(site_arr[m_ca])), f"fit {fit}: calib site in training"
        assert not (tr_sites & set(site_arr[m_te])), f"fit {fit}: test site in training"
        print(f"FIT {scenario}_{target} fit={fit} train_sites={len(tr_sites)} train_rows={int(m_tr.sum())} "
              f"calib_sites={len(set(site_arr[m_ca]))} calib_rows={int(m_ca.sum())} "
              f"test_sites={len(set(site_arr[m_te]))} test_rows={int(m_te.sum())}", flush=True)

        pq, sc = out_dir / f"fit_{fit}.parquet", out_dir / f"fit_{fit}.json"
        done = False
        if sc.exists() and pq.exists():
            try:
                side = json.loads(sc.read_text())
                done = side.get("complete") is True and side.get("cache_key") == sha
            except json.JSONDecodeError:
                done = False
        if done:
            print(f"SKIP fit_{fit} (complete, same cache key: config + models.py + daily tables)", flush=True)
            res = pd.read_parquet(pq)
            seconds[fit] = side["seconds"]
        else:
            t1 = time.time()
            m_pred = m_ca | m_te
            ms = models.make_models(cfg, n_jobs)
            pred = models.fit_predict(ms, cfg, X_all[m_tr], rows["y"].to_numpy()[m_tr], X_all[m_pred])
            sub = rows.loc[m_pred, ["site_id", "date", "y"]].reset_index(drop=True)
            role = np.where(m_ca[m_pred], "calib", ("test" if fit == "full" else "test_fold"))
            res = pd.concat([sub, pd.DataFrame({"role": role, "fit": fit}), pred], axis=1)
            secs = round(time.time() - t1, 1)
            res.to_parquet(pq, index=False)
            sc.write_text(json.dumps({"complete": True, "cache_key": sha, "config_sha256": cfg_sha, "n_train_rows": int(m_tr.sum()),
                                      "n_train_sites": len(tr_sites), "seconds": secs}))
            seconds[fit] = secs
            print(f"DONE fit_{fit} seconds={secs}", flush=True)
        parts.append(res)

        cal = res[res["role"] == "calib"]
        if len(cal):
            tr_rows = rows[m_tr]
            ca_rows = rows[m_ca]
            clim = models.climatology_predict(tr_rows, ca_rows, "y")
            # res calib rows are in the same order as ca_rows (row order preserved by masks)
            assert (cal["site_id"].to_numpy() == ca_rows["site_id"].to_numpy()).all()
            y = cal["y"].to_numpy()
            xgb_sq += float(((cal["xgb_mean"].to_numpy() - y) ** 2).sum())
            clim_sq += float(((clim.to_numpy() - y) ** 2).sum())
            n_oof += len(cal)
            lgb_cross += int((cal["lgb_q05"] > cal["lgb_q95"]).sum())
            qrf_cross += int((cal["qrf_q05"] > cal["qrf_q95"]).sum())
            n_cross += len(cal)

    preds = pd.concat(parts, ignore_index=True)
    preds.to_parquet(out_dir / "preds.parquet", index=False)
    man = {
        "scenario": scenario, "target": target, "dry": dry, "fake_quantile_models": models.fake_quantile_models_on(),
        "features": features, "folds": cfg["folds"],
        "rows_per_role": {k: int(v) for k, v in preds.groupby("role").size().items()},
        "sites_per_role": {k: int(v) for k, v in preds.groupby("role")["site_id"].nunique().items()},
        "config_sha256": cfg_sha, "cache_key": sha, "daily_sha256": data_sha,
        "models_py_sha256": models.code_sha256(),
        "versions": {k: _version(k) for k in ["xgboost", "lightgbm", "quantile-forest", "scikit-learn", "numpy",
                                              "pandas"]},
        "seconds_per_fit": seconds, "started_utc": t0, "finished_utc": _now(),
    }
    (out_dir / "manifest.json").write_text(json.dumps(man, indent=1))
    r_x = (xgb_sq / max(n_oof, 1)) ** 0.5
    r_c = (clim_sq / max(n_oof, 1)) ** 0.5
    print(f"SANITY {scenario} {target} oof_rmse_xgb={r_x:.4f} oof_rmse_clim={r_c:.4f} ratio={r_x / r_c:.3f} "
          f"lgb_cross_rate={lgb_cross / max(n_cross, 1):.4f} qrf_cross_rate={qrf_cross / max(n_cross, 1):.4f}")


if __name__ == "__main__":
    main()
