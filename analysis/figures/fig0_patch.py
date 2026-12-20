"""TESSERA v1.1 embedding patches around two towers for the method figure (fig 0): a size_px x size_px read (10 m pixels),
reduced to 3 principal components and stretched to an RGB image (2nd-98th percentile per component). Display only; the
features used by stage 04b are the registered window means, not these images. Run in the tessera env inside a batch job; its own cache dir, so the stage-04 cache is untouched."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(os.environ.get("FC_ROOT", "."))
SITES = ["US-Tw4", "DE-RuR"]


def to_rgb(patch):
    P = np.asarray(patch, dtype=np.float32)
    h, w, c = P.shape
    flat = P.reshape(-1, c)
    ok = np.isfinite(flat).all(axis=1)
    X = flat[ok]
    mu = X.mean(axis=0)
    sub = X[:: max(1, len(X) // 40000)] - mu
    _, S, Vt = np.linalg.svd(sub, full_matrices=False)
    evr = (S ** 2) / (S ** 2).sum()
    pcs = np.full((flat.shape[0], 3), np.nan, np.float32)
    pcs[ok] = (X - mu) @ Vt[:3].T
    rgb = np.zeros((flat.shape[0], 3), np.float32)
    for k in range(3):
        lo, hi = np.nanpercentile(pcs[ok, k], [2, 98])
        rgb[:, k] = np.clip((pcs[:, k] - lo) / (hi - lo + 1e-12), 0, 1)
    rgb[~ok] = 1.0
    return (rgb.reshape(h, w, 3) * 255).astype(np.uint8), ok.reshape(h, w), [float(v) for v in evr[:3]]


def main():
    out = Path(os.environ.get("FC_OUT_DIR", str(ROOT / "runs/fig0_assets")))
    out.mkdir(parents=True, exist_ok=True)
    cache = os.environ.get("FC_TESSERA_CACHE_FIG", str(ROOT / "cache/tessera_fig0"))
    size = int(os.environ.get("FC_PATCH_PX", "401"))
    from geotessera.store import GeoTesseraZarr
    gt = GeoTesseraZarr(cache_dir=cache)
    print(f"PATCH build={gt.build_version} years={list(gt.years)} size_px={size} cache={cache} out={out}", flush=True)
    coords = pd.read_csv(ROOT / "data/daily/sites.csv").drop_duplicates("site_id").set_index("site_id")
    reads = pd.read_csv(ROOT / "runs/stage04_tessera/reads.csv")
    meta, bad = {}, 0
    for sid in SITES:
        r = reads[(reads["site_id"] == sid) & (reads["status"] == "ok")]
        year = int(r["emb_year"].max()) if len(r) else int(max(gt.years))
        lat, lon = float(coords.loc[sid, "tower_lat"]), float(coords.loc[sid, "tower_lon"])
        try:
            patch, _, crs = gt.read_patch(lon, lat, year, size)
            rgb, ok, evr = to_rgb(patch)
            np.save(out / f"patch_{sid}.npy", rgb)
            meta[sid] = {"year": year, "lat": lat, "lon": lon, "size_px": size, "pixel_m": 10, "crs": str(crs),
                         "valid_frac": float(ok.mean()), "pc_explained_var": evr}
            print(f"PATCH {sid} {year} ok valid={ok.mean():.3f} evr={np.round(evr, 3).tolist()} crs={crs}", flush=True)
        except Exception as e:  # recorded, never silently dropped
            bad += 1
            meta[sid] = {"year": year, "error": f"{type(e).__name__}: {str(e)[:200]}"}
            print(f"PATCH {sid} {year} ERROR {type(e).__name__}: {str(e)[:200]}", flush=True)
    (out / "patch_meta.json").write_text(json.dumps(meta, indent=1))
    print(f"DONE patches ok={len(SITES) - bad}/{len(SITES)}", flush=True)
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
