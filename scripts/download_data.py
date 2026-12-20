#!/usr/bin/env python3
"""Download the 207 per-site CSV files of the FLUXtrapolation data set and check each file's MD5.

Source: Harvard Dataverse, doi:10.7910/DVN/Q1MPVG (CC BY 4.0). The file list, MD5 sums and sizes
are read from data_manifest/dataverse_manifest.tsv (tab separated: file id, name, md5, size).

Usage, from the repository root:
    python3 scripts/download_data.py

Files go to $FC_RAW (default: $FC_ROOT/data/raw/sites; FC_ROOT defaults to the current directory).
A file whose MD5 already matches is skipped, so an interrupted run can be repeated.
Other variables: FC_MANIFEST (manifest path), FC_EXPECT (expected number of CSV files, default 207).
"""
import hashlib
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

URL = "https://dataverse.harvard.edu/api/access/datafile/{id}?format=original"
RETRIES = 3
RETRY_DELAY_S = 5
TIMEOUT_S = 900


def md5_of(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(url, dest):
    last = None
    for attempt in range(1, RETRIES + 1):
        try:
            with urllib.request.urlopen(url, timeout=TIMEOUT_S) as r, open(dest, "wb") as f:
                while True:
                    chunk = r.read(1 << 20)
                    if not chunk:
                        break
                    f.write(chunk)
            return
        except (urllib.error.URLError, OSError) as e:
            last = e
            if attempt < RETRIES:
                time.sleep(RETRY_DELAY_S)
    raise RuntimeError(f"download failed after {RETRIES} tries: {url}: {last}")


def main():
    root = Path(os.environ.get("FC_ROOT", "."))
    raw = Path(os.environ.get("FC_RAW", str(root / "data/raw/sites")))
    manifest = Path(os.environ.get("FC_MANIFEST", str(root / "data_manifest/dataverse_manifest.tsv")))
    expect = int(os.environ.get("FC_EXPECT", "207"))
    if not manifest.is_file():
        sys.exit(f"FAIL manifest not found: {manifest}")
    rows = [ln.rstrip("\n").split("\t") for ln in manifest.read_text().splitlines() if ln.strip()]
    print(f"manifest={manifest} rows={len(rows)} raw={raw}")
    raw.mkdir(parents=True, exist_ok=True)
    n_new = n_skip = n_bad = 0
    for fid, name, md5, _size in rows:
        out = raw / name
        if out.is_file() and out.stat().st_size > 0 and md5_of(out) == md5:
            n_skip += 1
            continue
        part = out.with_name(out.name + ".part")
        fetch(URL.format(id=fid), part)
        part.replace(out)
        got = md5_of(out)
        if got != md5:
            print(f"MD5_MISMATCH {name} got={got} want={md5}")
            n_bad += 1
        n_new += 1
    n_files = len(list(raw.glob("*.csv")))
    nbytes = sum(p.stat().st_size for p in raw.glob("*.csv"))
    print(f"RESULT downloaded={n_new} skipped_ok={n_skip} md5_mismatch={n_bad} csv_files={n_files} bytes={nbytes}")
    if n_bad == 0 and n_files == expect:
        print("PASS")
        return 0
    print("FAIL")
    return 1


if __name__ == "__main__":
    sys.exit(main())
