"""Stage 05a fetch: the pinned CarbonBench files into $FC_CB_DIR.

Small JSONs, target_fluxes_v2.parquet and MOD09GA.parquet are downloaded whole and verified (size, sha256 for the parquet
files, md5 recorded for the JSONs). ERA5.parquet (5.0 GB) is not stored: only site, date and the six Minimal columns are read
by HTTP range requests after the server's linked size and etag are checked, and written to era5_minimal.parquet.
Env: FC_ROOT, FC_CB_DIR (default $FC_ROOT/data/carbonbench). Exit 1 on any failure.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "src"))
from fluxcp import carbonbench as cb  # noqa: E402

ROOT = Path(os.environ.get("FC_ROOT", HERE))
CB = Path(os.environ.get("FC_CB_DIR", ROOT / "data" / "carbonbench"))


def main():
    CB.mkdir(parents=True, exist_ok=True)
    files, bad = {}, 0
    print(f"FETCH root={ROOT} cb_dir={CB} revision={cb.REVISION}", flush=True)
    for f in [*cb.JSON_SIZES, "target_fluxes_v2.parquet", "MOD09GA.parquet"]:
        t = time.time()
        try:
            rec = cb.download_verified(f, CB)
            files[f] = {"size": rec["size"], "md5": rec["md5"], "sha256": rec["sha256"], "sha256_pinned": rec["sha256_pinned"],
                        "status": rec["status"], "url": cb.file_url(f)}
            print(f"PASS {f} {rec['status']} size={rec['size']} md5={rec['md5']} ({time.time() - t:.0f} s)", flush=True)
        except Exception as e:  # noqa: BLE001
            bad += 1
            print(f"FAIL {f}: {e!r}", flush=True)
    try:
        cb.check_feature_sets(CB / "feature_sets.json")
        print("PASS feature_sets.json minimal == the six registered columns", flush=True)
    except Exception as e:  # noqa: BLE001
        bad += 1
        print(f"FAIL feature_sets.json: {e!r}", flush=True)
    dest = CB / "era5_minimal.parquet"
    t = time.time()
    try:
        if dest.exists() and pq.ParquetFile(dest).metadata.num_rows == cb.ERA5_ROWS \
                and {"site", "date", *cb.ERA5_MINIMAL} <= set(pq.read_schema(dest).names):
            info = {"status": "verified_existing", "rows": cb.ERA5_ROWS, "dest_md5": cb.file_md5(dest)}
        else:
            info = {"status": "read_by_range", **cb.read_era5_minimal(dest)}
        files["era5_minimal.parquet"] = {**info, "source_size": cb.PINS[cb.ERA5_FILE][1], "source_sha256": cb.PINS[cb.ERA5_FILE][0],
                                         "md5": info["dest_md5"], "size": dest.stat().st_size, "url": cb.file_url(cb.ERA5_FILE)}
        print(f"PASS era5_minimal.parquet {info['status']} rows={info['rows']} md5={info['dest_md5']} ({time.time() - t:.0f} s)",
              flush=True)
    except Exception as e:  # noqa: BLE001
        bad += 1
        print(f"FAIL era5_minimal.parquet: {e!r}", flush=True)
    with open(CB / "fetch_manifest.json", "w") as fh:
        json.dump({"repo": cb.REPO, "revision": cb.REVISION, "files": files, "n_failed": bad}, fh, indent=2)
    print("PASS fetch complete" if bad == 0 else f"FAIL {bad} file(s)", flush=True)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
