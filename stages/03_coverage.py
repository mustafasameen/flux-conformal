"""Stage 03: conformal calibration + coverage evaluation for one (scenario, target) task."""
import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))

import pandas as pd  # noqa: E402

from fluxcp import evaluate as ev  # noqa: E402

TASKS = ev.CELLS
ALPHA, SEED = 0.10, 0


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    t0 = _now()
    allow = os.environ.get("FC_ALLOW_DRY", "0") == "1"
    root = Path(os.environ.get("FC_ROOT", "."))
    daily = Path(os.environ.get("FC_DAILY", str(root / "data/daily")))
    in_root = Path(os.environ.get("FC_IN_ROOT", str(root / ("runs/stage02_dry" if allow else "runs/stage02"))))
    out_root = Path(os.environ.get("FC_OUT_ROOT", str(root / ("runs/stage03_dry" if allow else "runs/stage03"))))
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
    print(f"== stage 03 preflight == task={task} cell={cell} in={in_dir} out={out_dir} dry={dry} fake={fake} "
          f"n_boot={n_boot}")

    preds_path = in_dir / "preds.parquet"
    preds = pd.read_parquet(preds_path)
    sites = pd.read_csv(daily / "sites.csv")[["site_id", "igbp"]]
    preds = preds.merge(sites, on="site_id", how="left")
    assert preds["igbp"].notna().all(), "sites missing from sites.csv"
    calib = preds[preds["role"] == "calib"].reset_index(drop=True)
    test = preds[preds["role"] == "test"].reset_index(drop=True)
    assert len(calib) and len(test), "no calib or test rows"

    intervals, info = ev.build_arms(calib, test, alpha=ALPHA)
    ps = ev.per_site_all(intervals, ALPHA)
    summ = ev.summary_table(intervals, ps, n_boot=n_boot, seed=SEED)
    contr = ev.contrast_table(ps, n_boot=n_boot, seed=SEED)

    out_dir.mkdir(parents=True, exist_ok=True)
    intervals.to_parquet(out_dir / "intervals.parquet", index=False)
    ps.to_csv(out_dir / "per_site.csv", index=False)
    summ.to_csv(out_dir / "summary.csv", index=False)
    contr.to_csv(out_dir / "contrasts.csv", index=False)
    if scenario == "TA40":
        ev.florida_table(ps).to_csv(out_dir / "florida.csv", index=False)

    def clean(o):
        if isinstance(o, dict):
            return {k: clean(v) for k, v in o.items()}
        return ev._fin(o) if isinstance(o, float) else o
    (out_dir / "calib.json").write_text(json.dumps(clean(info), indent=1))
    man = {
        "scenario": scenario, "target": target, "input_preds_sha256": _sha(preds_path),
        "code_sha256": {"src/fluxcp/evaluate.py": _sha(HERE.parent / "src/fluxcp/evaluate.py"),
                        "stages/03_coverage.py": _sha(__file__)},
        "n_calib_rows": len(calib), "n_calib_sites": int(calib["site_id"].nunique()),
        "n_test_rows": len(test), "n_test_sites": int(test["site_id"].nunique()),
        "alpha": ALPHA, "seed": SEED, "n_boot": n_boot, "dry": dry, "fake_quantile_models": fake,
        "started_utc": t0, "finished_utc": _now()}
    (out_dir / "manifest.json").write_text(json.dumps(man, indent=1))

    for arm in ev.ARMS:
        g = lambda m: ev.get(summ, arm, m)  # noqa: E731
        print(f"ARM {scenario} {target} {arm} cov_site={g('site_weighted_coverage'):.4f} "
              f"cov_p10={g('p10_site_coverage'):.4f} share_below80={g('share_sites_below'):.4f} "
              f"width={g('mean_width'):.4f} rel_width={g('mean_rel_width'):.4f}")


if __name__ == "__main__":
    main()
