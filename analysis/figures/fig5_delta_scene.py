"""Figure 5 asset: one TESSERA v1.1 embedding scene over the five Sacramento-San Joaquin Delta test towers.

Runs in envs/tessera (Python 3.12, geotessera 0.11.1) inside a burst job. Reads one square patch
centred on the towers' bounding box, projects every valid pixel on the first three principal components of the scene's
own pixels (a display transform only; the model's covariates are the stage-04b PCs of window means), stretches each
component between its 2nd and 98th percentile, and saves an 8-bit RGB with each tower's pixel position.

Known answer before anything is written: each tower's pixel vector in the patch equals sample_points at the tower
(max abs difference <= 1e-5), so the tower marks sit on the pixels the model read.
Writes FC_OUT_DIR/{delta_scene.npz, manifest.json}."""
import json
import math
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

DELTA = ["US-Sne", "US-Snf", "US-Tw1", "US-Tw3", "US-Tw4"]


def pca_rgb(patch):
    """(H, W, B) float -> (H, W, 3) uint8 from the first three PCs of the valid pixels; invalid pixels white."""
    h, w, b = patch.shape
    x = patch.reshape(-1, b)
    ok = np.isfinite(x).all(axis=1)
    xc = x[ok].astype(np.float32)
    xc -= xc.mean(axis=0)
    cov = (xc.T.astype(np.float64) @ xc.astype(np.float64)) / max(len(xc) - 1, 1)
    vals, vecs = np.linalg.eigh(cov)
    idx = np.argsort(vals)[::-1][:3]
    v3 = vecs[:, idx]
    v3 = v3 * np.sign(v3[np.abs(v3).argmax(axis=0), range(3)])  # fixed sign: largest loading positive
    s = xc @ v3.astype(np.float32)
    lo, hi = np.percentile(s, 2, axis=0), np.percentile(s, 98, axis=0)
    u = np.clip((s - lo) / np.where(hi > lo, hi - lo, 1.0), 0, 1)
    rgb = np.full((h * w, 3), 255, np.uint8)
    rgb[ok] = np.round(u * 255).astype(np.uint8)
    return rgb.reshape(h, w, 3), (vals[idx] / vals.sum()).tolist(), int((~ok).sum())


def pixel_of(x, y, transform):
    """Row, col of the pixel holding projected point (x, y); transform = Affine(a, b, c, d, e, f), north-up."""
    a, b, c, d, e, f = tuple(transform)[:6]
    assert b == 0 and d == 0, "rotated grid"
    return int(math.floor((y - f) / e)), int(math.floor((x - c) / a))


def selftest():
    rng = np.random.default_rng(0)
    p = rng.normal(size=(20, 30, 8)).astype(np.float32)
    p[0, 0] = np.nan
    rgb, evr, n_nan = pca_rgb(p)
    assert rgb.shape == (20, 30, 3) and rgb.dtype == np.uint8 and n_nan == 1 and (rgb[0, 0] == 255).all()
    assert evr[0] >= evr[1] >= evr[2] > 0
    tr = (10.0, 0.0, 500000.0, 0.0, -10.0, 4200000.0)
    assert pixel_of(500005.0, 4199995.0, tr) == (0, 0)
    assert pixel_of(500000.0 + 10 * 7 + 3, 4200000.0 - 10 * 4 - 1, tr) == (4, 7)
    print("SELFTEST PASS", flush=True)


def main():
    selftest()
    if os.environ.get("FC_SELFTEST_ONLY", "0") == "1":
        return 0
    root = Path(os.environ.get("FC_ROOT", "."))
    out = Path(os.environ.get("FC_OUT_DIR", str(root / "runs/fig5_scene")))
    cache = os.environ.get("FC_TESSERA_CACHE", str(root / "cache/tessera_reads"))
    year = int(os.environ.get("FC_SCENE_YEAR", "2018"))
    size = int(os.environ.get("FC_SCENE_PX", "1201"))
    s = pd.read_csv(root / "data/daily/sites.csv").drop_duplicates("site_id").set_index("site_id").loc[DELTA]
    lat0 = float((s.tower_lat.min() + s.tower_lat.max()) / 2)
    lon0 = float((s.tower_lon.min() + s.tower_lon.max()) / 2)
    import geotessera
    from geotessera.store import GeoTesseraZarr
    from pyproj import Transformer
    gt = GeoTesseraZarr(cache_dir=cache)
    print(f"== fig5 Delta scene == {datetime.now(timezone.utc).isoformat(timespec='seconds')} geotessera="
          f"{geotessera.__version__} store={gt.url} model={gt.model_version} year={year} size_px={size} "
          f"centre=({lon0:.5f},{lat0:.5f}) out={out}", flush=True)
    t = time.time()
    patch, transform, crs = gt.read_patch(lon0, lat0, year, size)
    patch = np.asarray(patch, dtype=np.float32)
    print(f"READ patch {patch.shape} crs={str(crs)[:60]} transform={tuple(transform)[:6]} {time.time() - t:.1f}s",
          flush=True)
    to_utm = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    pts = np.asarray(gt.sample_points(list(zip(s.tower_lon, s.tower_lat)), year), dtype=np.float32)
    rc, diffs = [], []
    for i, sid in enumerate(DELTA):
        x, y = to_utm.transform(float(s.loc[sid, "tower_lon"]), float(s.loc[sid, "tower_lat"]))
        r, c = pixel_of(x, y, transform)
        v = patch[r, c]
        dmax = float(np.abs(v - pts[i]).max()) if np.isfinite(v).all() and np.isfinite(pts[i]).all() else float("nan")
        rc.append((r, c))
        diffs.append(dmax)
        print(f"TOWER {sid} pixel row={r} col={c} |patch - sample_points|max={dmax}", flush=True)
    ok = all(np.isfinite(d) and d <= 1e-5 for d in diffs)
    print(f"KNOWN_ANSWER tower pixels match sample_points -> {'PASS' if ok else 'FAIL'}", flush=True)
    if not ok:
        return 1
    rgb, evr, n_nan = pca_rgb(patch)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "delta_scene.npz", rgb=rgb, tower_rc=np.array(rc, dtype=np.int32),
                        tower_ids=np.array(DELTA), pixel_m=np.float32(abs(tuple(transform)[0])))
    man = {"stage": "fig5_delta_scene", "geotessera": geotessera.__version__, "store": gt.url,
           "model_version": gt.model_version, "year": year, "size_px": size, "centre_lonlat": [lon0, lat0],
           "crs": str(crs), "transform": list(tuple(transform)[:6]), "towers": DELTA, "tower_rc": rc,
           "tower_vs_sample_points_maxabs": diffs, "known_answer_pass": ok, "explained_variance_ratio_pc123": evr,
           "n_invalid_pixels": n_nan, "stretch": "per-component 2nd-98th percentile",
           "finished_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    (out / "manifest.json").write_text(json.dumps(man, indent=1))
    print(f"WROTE {out}/delta_scene.npz rgb={rgb.shape} evr={np.round(evr, 3).tolist()} invalid={n_nan}", flush=True)
    return 0


if __name__ == "__main__":
    try:
        rc_ = main() or 0
    except BaseException:
        import traceback
        traceback.print_exc()
        rc_ = 1
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(rc_)
