"""Stage 04a: TESSERA embeddings around each flux tower. Runs in envs/tessera (Python 3.12,
geotessera==0.11.1, reviewed at commit db254871). One square patch of FC_SIZE_PX 10-m pixels per (tower, embedding year),
centred on the tower; footprint means over three centred windows (25, 51, 101 px; ~125, 250, 500 m half-width).
Embedding year = the data year clamped to the store's years (TESSERA v1.1: 2017-2025).

Known answers before any tower is read: (1) the README probe point returns a finite 128-vector; (2) per tower, the
patch centre pixel equals sample_points at the tower to 1e-6 (our cropping is centred on the tower).
Writes FC_OUT_DIR/{embeddings.parquet, reads.csv, manifest.json}; resumes from reads.csv (done pairs are skipped).
FC_FAKE_TESSERA=1 replaces the store with a deterministic stub (local dry runs only; the manifest records it)."""
import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

WINDOWS = (25, 51, 101)
PROBE = (0.12, 52.20, 2024)  # geotessera README example point (lon, lat, year)


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _dir_bytes(p):
    p = Path(p)
    if not p.exists():
        return 0
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file())


class _FakeStore:
    """Deterministic stand-in with the two methods we call (TEST ONLY)."""
    years = list(range(2017, 2026))
    model_version, build_version, url = "FAKE", "FAKE", "fake://"

    def _vec(self, lon, lat, year):
        seed = int(hashlib.md5(f"{lon:.5f},{lat:.5f},{year}".encode()).hexdigest()[:8], 16)
        return np.random.default_rng(seed).normal(size=128).astype(np.float32)

    def sample_points(self, coords, year):
        return np.stack([self._vec(lon, lat, year) for lon, lat in coords])

    def probe(self, lon, lat, year):
        return self._vec(lon, lat, year), "valid"

    def read_patch(self, lon, lat, year, size_px):
        rng = np.random.default_rng(abs(hash((round(lon, 5), round(lat, 5), year))) % 2**32)
        patch = rng.normal(size=(size_px, size_px, 128)).astype(np.float32)
        patch[size_px // 2, size_px // 2] = self._vec(lon, lat, year)
        patch[0, :5] = np.nan  # a few missing pixels at the edge
        return patch, None, "EPSG:32600"


def window_means(patch, windows=WINDOWS):
    n = patch.shape[0]
    c = n // 2
    out = {}
    for w in windows:
        if w > n:
            continue
        h = w // 2
        sub = patch[c - h:c + h + 1, c - h:c + h + 1].reshape(-1, patch.shape[2])
        ok = np.isfinite(sub).all(axis=1)
        out[w] = (sub[ok].mean(axis=0) if ok.any() else np.full(patch.shape[2], np.nan, np.float32), int(ok.sum()), sub.shape[0])
    return out


def site_years(daily_path, sites_path, years_avail, limit_sites=None, only_sites=None):
    d = pd.read_parquet(daily_path, columns=["site_id", "date", "valid_GPP", "valid_ET"])
    d = d[d["valid_GPP"].astype(bool) | d["valid_ET"].astype(bool)]
    d["year"] = pd.to_datetime(d["date"]).dt.year
    sy = d.groupby(["site_id", "year"]).size().rename("n_valid_days").reset_index()
    lo, hi = min(years_avail), max(years_avail)
    sy["emb_year"] = sy["year"].clip(lo, hi)
    s = pd.read_csv(sites_path)[["site_id", "tower_lat", "tower_lon"]].drop_duplicates("site_id")
    sy = sy.merge(s, on="site_id", how="left")
    assert sy[["tower_lat", "tower_lon"]].notna().all().all(), "site without coordinates"
    if only_sites:
        sy = sy[sy["site_id"].isin(only_sites)]
    if limit_sites:
        keep = sorted(sy["site_id"].unique())[:limit_sites]
        sy = sy[sy["site_id"].isin(keep)]
    return sy


def main():
    root = Path(os.environ.get("FC_ROOT", "."))
    daily = Path(os.environ.get("FC_DAILY", str(root / "data/daily")))
    out = Path(os.environ.get("FC_OUT_DIR", str(root / "runs/stage04_tessera")))
    cache = os.environ.get("FC_TESSERA_CACHE", str(root / "cache/tessera_reads"))
    size_px = int(os.environ.get("FC_SIZE_PX", "101"))
    limit = int(os.environ.get("FC_LIMIT_SITES", "0")) or None
    only = [s for s in os.environ.get("FC_ONLY_SITES", "").split(":") if s]
    fake = os.environ.get("FC_FAKE_TESSERA", "0") == "1"
    max_reads = int(os.environ.get("FC_MAX_READS", "0")) or None

    if fake:
        gt, gtv = _FakeStore(), "FAKE"
    else:
        import geotessera
        from geotessera.store import GeoTesseraZarr
        gtv = getattr(geotessera, "__version__", "?")
        gt = GeoTesseraZarr(cache_dir=cache)
    print(f"== stage 04a TESSERA fetch == {_now()} geotessera={gtv} store={gt.url} model={gt.model_version} "
          f"build={gt.build_version} years={gt.years} size_px={size_px} windows={WINDOWS} cache={cache} out={out} "
          f"limit_sites={limit} only_sites={only} fake={fake}", flush=True)

    # known answer 1: the README probe point
    v, st = gt.probe(*PROBE[:2], year=PROBE[2]) if not fake else gt.probe(*PROBE)
    v = np.asarray(v, dtype=float)
    ok1 = v.shape == (128,) and np.isfinite(v).all()
    print(f"KNOWN_ANSWER probe {PROBE}: shape={v.shape} status={st} finite={np.isfinite(v).all()} -> {'PASS' if ok1 else 'FAIL'}",
          flush=True)
    if not ok1:
        sys.exit(1)

    sy = site_years(daily / "daily.parquet", daily / "sites.csv", gt.years, limit, only)
    pairs = sy.drop_duplicates(["site_id", "emb_year"])[["site_id", "emb_year", "tower_lat", "tower_lon"]]
    print(f"SITE_YEARS rows={len(sy)} sites={sy['site_id'].nunique()} unique (site, emb_year) pairs={len(pairs)} "
          f"data years {sy['year'].min()}-{sy['year'].max()}; clamped rows={(sy['year'] != sy['emb_year']).sum()}", flush=True)

    out.mkdir(parents=True, exist_ok=True)
    reads_p, emb_p = out / "reads.csv", out / "embeddings.parquet"
    reads = pd.read_csv(reads_p) if reads_p.exists() else pd.DataFrame()
    embs = pd.read_parquet(emb_p) if emb_p.exists() else pd.DataFrame()
    done = set(zip(reads["site_id"], reads["emb_year"])) if len(reads) else set()
    print(f"RESUME done_pairs={len(done)}", flush=True)
    new_reads, new_embs = [], []
    b0 = _dir_bytes(cache)
    n = 0

    def flush():
        nonlocal reads, embs, new_reads, new_embs
        if new_reads:
            reads = pd.concat([reads, pd.DataFrame(new_reads)], ignore_index=True)
            reads.to_csv(reads_p, index=False)
        if new_embs:
            embs = pd.concat([embs, pd.DataFrame(new_embs)], ignore_index=True)
            embs.to_parquet(emb_p, index=False)
        new_reads, new_embs = [], []

    for r in pairs.itertuples(index=False):
        if (r.site_id, int(r.emb_year)) in done:
            continue
        if max_reads and n >= max_reads:
            break
        t = time.time()
        status, centre_diff = "ok", np.nan
        try:
            patch, _, crs = gt.read_patch(r.tower_lon, r.tower_lat, int(r.emb_year), size_px)
            patch = np.asarray(patch, dtype=np.float32)
            pt = np.asarray(gt.sample_points([(r.tower_lon, r.tower_lat)], int(r.emb_year)), dtype=np.float32)[0]
            cen = patch[size_px // 2, size_px // 2]
            if np.isfinite(cen).all() and np.isfinite(pt).all():
                centre_diff = float(np.abs(cen - pt).max())
            wm = window_means(patch)
        except Exception as e:  # recorded, never silently dropped
            status, wm, crs = f"error:{type(e).__name__}:{str(e)[:120]}", {}, ""
        secs = round(time.time() - t, 2)
        b1 = _dir_bytes(cache)
        row = {"site_id": r.site_id, "emb_year": int(r.emb_year), "seconds": secs, "status": status, "crs": str(crs),
               "centre_vs_point_maxabs": centre_diff, "cache_bytes_delta": b1 - b0}
        for w, (m, nv, nt) in wm.items():
            row[f"n_valid_{w}"], row[f"n_total_{w}"] = nv, nt
            new_embs.append({"site_id": r.site_id, "emb_year": int(r.emb_year), "window_px": w, "n_valid": nv, "n_total": nt,
                             **{f"e{i:03d}": float(m[i]) for i in range(len(m))}})
        new_reads.append(row)
        b0 = b1
        n += 1
        print(f"READ {r.site_id} {int(r.emb_year)} {status} {secs}s bytes={row['cache_bytes_delta']} centre_diff={centre_diff} "
              f"valid51={row.get('n_valid_51')}", flush=True)
        if n % 10 == 0:
            flush()
    flush()

    rd = reads
    ok = rd[rd["status"] == "ok"] if len(rd) else rd
    cd = ok["centre_vs_point_maxabs"].dropna() if len(ok) else pd.Series(dtype=float)
    ka2 = bool(len(cd)) and float(cd.max()) <= 1e-6
    man = {"stage": "04a_tessera_fetch", "geotessera": gtv, "store": gt.url, "model_version": gt.model_version,
           "build_version": gt.build_version, "years": list(gt.years), "size_px": size_px, "windows": list(WINDOWS),
           "fake": fake, "n_pairs_total": int(len(pairs)), "n_reads_ok": int(len(ok)), "n_reads_error": int(len(rd) - len(ok)),
           "known_answer_probe": bool(ok1), "known_answer_centre_maxabs": float(cd.max()) if len(cd) else None,
           "known_answer_centre_pass": ka2, "seconds_median": float(ok["seconds"].median()) if len(ok) else None,
           "cache_bytes_per_read_median": float(ok["cache_bytes_delta"].median()) if len(ok) else None,
           "cache_bytes_total": int(_dir_bytes(cache)), "finished_utc": _now()}
    (out / "manifest.json").write_text(json.dumps(man, indent=1))
    print("MANIFEST " + json.dumps(man), flush=True)
    print(f"KNOWN_ANSWER centre pixel vs sample_points max abs diff={man['known_answer_centre_maxabs']} -> "
          f"{'PASS' if ka2 else 'FAIL'}", flush=True)
    if not ka2 or (len(ok) == 0):
        sys.exit(1)


if __name__ == "__main__":
    main()
