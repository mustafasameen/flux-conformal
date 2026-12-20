"""Stage 05b: QRF fits on CarbonBench, one (target, fit) per array task.

SLURM_ARRAY_TASK_ID 0..32 -> target in (GPP, RECO, NEE) x fit in (0..9, full), GPP first. Env: FC_TARGET, FC_FIT ("all" = the 11 fits
in sequence), FC_N_TREES (300), FC_N_THREADS, FC_ROOT, FC_CB_DIR, FC_AUDIT (runs/stage05a_cb_audit), FC_OUT_ROOT
(runs/stage05b_cb_models; runs/stage05b_cb_models_smoke when FC_N_TREES != 300), FC_CONFIG (configs/stage02.yaml), FC_DRY=1 (the
registered md5 prefixes of K6 are not enforced; the audit directory is a fixture's).
K6 first: the audit's folds, vectors, calibration list, test list and k are recomputed and must equal the audit manifest's K6 block.
Output <out>/<target>/fit_<f>.parquet and fit_<f>.json. A fit whose json says complete with the same config and code md5 is skipped.
"""
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE / "src"))

import pandas as pd  # noqa: E402

from fluxcp import carbonbench as cb  # noqa: E402
from fluxcp import cbmodel as cm  # noqa: E402
from fluxcp import models  # noqa: E402


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def main():
    t_start = time.time()
    root = Path(os.environ.get("FC_ROOT", str(HERE)))
    dry = os.environ.get("FC_DRY", "0") == "1"
    n_trees = int(os.environ.get("FC_N_TREES", "300"))
    cb_dir = Path(os.environ.get("FC_CB_DIR", str(root / "data" / "carbonbench")))
    audit = Path(os.environ.get("FC_AUDIT", str(root / "runs" / "stage05a_cb_audit")))
    default_out = "runs/stage05b_cb_models" if n_trees == 300 else "runs/stage05b_cb_models_smoke"
    out_root = Path(os.environ.get("FC_OUT_ROOT", str(root / default_out)))
    cfg_path = Path(os.environ.get("FC_CONFIG", str(HERE / "configs" / "stage02.yaml")))
    n_jobs = int(os.environ.get("FC_N_THREADS", os.environ.get("SLURM_CPUS_PER_TASK", "4")))
    tid = os.environ.get("SLURM_ARRAY_TASK_ID", os.environ.get("FC_TASK", "0"))
    t_default, f_default = cm.task_map(tid)
    target = os.environ.get("FC_TARGET", t_default)
    fit_sel = os.environ.get("FC_FIT", f_default)
    assert target in cm.TARGETS, f"unknown target {target}"
    fits = cm.FIT_IDS if fit_sel == "all" else [str(fit_sel)]
    assert set(fits) <= set(cm.FIT_IDS), f"unknown fit {fit_sel}"
    cfg = models.load_config(cfg_path, dry=False)
    cfg_sha = models.config_sha256(cfg)
    print(f"ARTIFACT BANNER stage 05b root={root} cb_dir={cb_dir} audit={audit} out={out_root} cfg={cfg_path} cfg_sha256={cfg_sha} "
          f"target={target} fits={fits} n_trees={n_trees} n_jobs={n_jobs} dry={dry} start={_now()}", flush=True)
    if models.fake_quantile_models_on():
        print("FAKE_QUANTILE_MODELS=1 (TEST ONLY: the QRF is an sklearn stand-in; never set in production runs)", flush=True)

    # ---- K6 first
    try:
        k6 = cm.k6_check(audit, registered=not dry)
    except (cm.K6Mismatch, FileNotFoundError, KeyError) as e:
        print(f"REFUSE K6: {e}", file=sys.stderr, flush=True)
        sys.exit(1)
    print("K6 PASS " + json.dumps(k6), flush=True)

    sites = pd.read_csv(audit / "sites.csv")
    folds = pd.read_csv(audit / "folds.csv")
    plan = {p["fit"]: p for p in cm.build_plan(sites, folds)}
    code = cm.code_md5(HERE / "src" / "fluxcp" / "cbmodel.py", Path(__file__))
    out_dir = out_root / target
    out_dir.mkdir(parents=True, exist_ok=True)

    todo = []
    for f in fits:
        cfg_fit = cm.fit_config(cfg, target, f, n_trees)
        js = out_dir / f"fit_{f}.json"
        done = False
        if js.exists() and (out_dir / f"fit_{f}.parquet").exists():
            try:
                side = json.loads(js.read_text())
                done = side.get("complete") is True and side.get("config") == cfg_fit and side.get("code_md5") == code
            except json.JSONDecodeError:
                done = False
        if done:
            print(f"SKIP fit_{f} (complete, same config and code md5)", flush=True)
        else:
            todo.append((f, cfg_fit))
    if not todo:
        print("DONE nothing to do", flush=True)
        return

    # ---- rows
    t0 = time.time()
    rows, counts = cm.load_rows(cb_dir)
    print(f"ROWS {len(rows)} complete-predictor days, {rows['site'].nunique()} sites, loaded in {time.time() - t0:.1f}s; "
          f"complete_rows(audit counts)=", end="", flush=True)
    ac = json.load(open(audit / "counts.json"))["join"]["complete_rows"]
    print(ac, flush=True)
    assert len(rows) == ac, f"row universe differs from the audit: {len(rows)} vs {ac}"
    X_all, names, n_unknown = cm.feature_matrix(rows)
    print(f"FEATURES {len(names)} columns; rows with an IGBP outside the official list (all-zero one-hot): {n_unknown}", flush=True)
    input_md5 = {f: cb.file_md5(cb_dir / f) for f in ("target_fluxes_v2.parquet", "MOD09GA.parquet", "era5_minimal.parquet",
                                                      "koppen_sites.json", "koppen_sites_short.json")}
    input_md5.update({f"audit/{f}": cb.file_md5(audit / f) for f in ("sites.csv", "folds.csv", "vectors.csv", "manifest.json")})
    input_md5["config"] = cb.file_md5(cfg_path)

    for f, cfg_fit in todo:
        item = plan[f]
        t1 = time.time()
        print(f"FIT {target} fit={f} train_sites={len(item['train_sites'])} pred_sites={len(item['pred_sites'])} n_trees={n_trees}",
              flush=True)
        res, meta = cm.fit_one(rows, X_all, item, target, cfg, n_trees, n_jobs)
        secs = round(time.time() - t1, 1)
        pq_path = out_dir / f"fit_{f}.parquet"
        tmp = out_dir / f"fit_{f}.parquet.part"
        res.to_parquet(tmp, index=False)
        os.replace(tmp, pq_path)
        side = {"complete": True, "seconds": secs, **meta, "n_trees": n_trees, "config": cfg_fit, "config_sha256": cfg_sha,
                "code_md5": code, "input_md5": input_md5, "versions": cm.versions(), "peak_rss_mb": round(cm.peak_rss_mb(), 1),
                "k6": k6, "finished_utc": _now()}
        (out_dir / f"fit_{f}.json").write_text(json.dumps(side, indent=1))
        print(f"DONE fit_{f} seconds={secs} train_rows={meta['n_train_rows']} pred_rows={meta['n_pred_rows']} "
              f"peak_rss_mb={side['peak_rss_mb']} md5={cb.file_md5(pq_path)}", flush=True)
    print(f"END total_seconds={time.time() - t_start:.1f}", flush=True)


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
