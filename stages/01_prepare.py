"""Stage 01: hourly site CSVs -> daily.parquet, sites.csv, manifest.json."""
import json
import multiprocessing as mp
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT_SRC = Path(__file__).resolve().parent.parent / "src"
sys.path.insert(0, str(ROOT_SRC))

import pandas as pd  # noqa: E402

from fluxcp import data  # noqa: E402


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _work(args):
    path, nonfeat = args
    return data.process_site(path, nonfeat)


def main():
    t0 = _now()
    root = Path(os.environ.get("FC_ROOT", "."))
    raw_dir = Path(os.environ.get("FC_RAW", str(root / "data/raw/sites")))
    out_dir = Path(os.environ.get("FC_OUT", str(root / "data/daily")))
    bench = Path(os.environ.get("FC_BENCH_REPO", str(root / "runs/bench_c1728fe")))
    n_workers = int(os.environ.get("FC_N_WORKERS", "8"))
    dry = os.environ.get("FC_DRY", "0") == "1"

    files = sorted(raw_dir.glob("*.csv"))
    n_found = len(files)
    if dry:
        files = files[:2]

    test_g, val_g, nonfeat = data.parse_benchmark_constants(bench)
    for k in data.SCENARIOS.values():
        assert k in test_g and k in val_g, k
    ta_test = set(test_g["TA40"])
    assert len(test_g["TA40"]) == 40 and {"US-SP1", "US-ONA", "US-xDS"} <= ta_test
    sizes = {k: {"test": len(test_g[k]), "val": len(val_g[k])} for k in data.SCENARIOS.values()}

    print("== stage 01 preflight ==")
    print(f"raw={raw_dir}\nout={out_dir}\nbench={bench}\nfiles_found={n_found} processing={len(files)} "
          f"workers={n_workers} dry={dry}")
    print(f"split sizes: {sizes}")
    assert files, f"no CSV files in {raw_dir}"

    tasks = [(str(f), nonfeat) for f in files]
    if n_workers > 1 and len(tasks) > 1:
        with mp.Pool(min(n_workers, len(tasks))) as pool:
            results = pool.map(_work, tasks, chunksize=1)
    else:
        results = [_work(t) for t in tasks]

    info = {i["site_id"]: i for _, i in results}
    daily = pd.concat([d for d, _ in results], ignore_index=True).sort_values(["site_id", "date"])
    feature_cols = [c for c in daily.columns
                    if c not in nonfeat and not c.startswith(data.PFT_PREFIX)
                    and c not in {"site_id", "date", "month", "doy", "igbp", "n_measured_hours"}
                    and not c.startswith("valid_")]
    daily = data.order_columns(daily, feature_cols).reset_index(drop=True)
    sites = data.build_sites_table(info, test_g, val_g)

    out_dir.mkdir(parents=True, exist_ok=True)
    daily.to_parquet(out_dir / "daily.parquet", index=False)
    sites.to_csv(out_dir / "sites.csv", index=False)

    manifest = {
        "input_dir": str(raw_dir), "n_files_found": n_found, "n_files_processed": len(files),
        "dry_run": dry,
        "per_site": {s: {k: v for k, v in i.items()} for s, i in info.items()},
        "days_dropped": {
            "hours_bad_time": sum(i["hours_dropped_bad_time"] for i in info.values()),
            "hours_duplicate_time": sum(i["hours_dropped_duplicate_time"] for i in info.values()),
            "days_without_valid_target": 0,
        },
        "sites_with_pft_problems": {s: i["pft_problem"] for s, i in info.items() if i["pft_problem"]},
        "split_list_sizes": sizes,
        "feature_columns": sorted(feature_cols),
        "benchmark_repo": str(bench), "benchmark_commit": data.benchmark_commit(bench),
        "code_version_sha256_data_py": data.code_version(),
        "started_utc": t0, "finished_utc": _now(),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=1, default=str))
    print(f"RESULT sites={len(sites)} daily_rows={len(daily)} "
          f"valid_GPP={int(daily['valid_GPP'].sum())} valid_ET={int(daily['valid_ET'].sum())} "
          f"valid_NEE={int(daily['valid_NEE'].sum())} pft_problems={len(manifest['sites_with_pft_problems'])}")


if __name__ == "__main__":
    main()
