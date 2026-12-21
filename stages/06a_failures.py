"""Stage 06a: A0 noise floor, A1 failure distribution, A3 direction and productive periods.
Cells spatial_GPP, spatial_ET, TA40_GPP, TA40_ET (test towers under A9 and A4, calibration towers under the leave-one-tower-out
global CQR threshold for A3) and CarbonBench GPP (G0, rule, wm; fixed descriptions of the stored intervals).
Env (defaults under FC_ROOT): FC_ROOT, FC_OUT_ROOT (runs/stage06), FC_STAGE03, FC_STAGE02, FC_SITES, FC_CB_INT, FC_CB_AUDIT, FC_CB_MODELS,
FC_N_SIM (2000), FC_N_BOOT (4000), FC_SEED (0), FC_FORCE (1 = overwrite), FC_DRY (1 = fixture, writes runs/stage06_dry),
FC_ALLOW_SMOKE (passed to the 05c fit loader). Outputs per cell dir: a0_floor.csv, a0_towers.csv, a1_distribution.csv, a1_towers.csv,
a3_direction_towers.csv, a3_direction_summary.csv, a3_productive.csv, a3_productive_towers.csv; manifest.json in the output root."""
import importlib.util
import json
import os
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE / "src"))
sys.path.insert(0, str(HERE / "tools"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from fluxcp import carbonbench as cb  # noqa: E402
from fluxcp import cbtest  # noqa: E402
from fluxcp import conformal as cf  # noqa: E402
from fluxcp import controls as ct  # noqa: E402
from fluxcp import failstruct as fs  # noqa: E402

CELLS = ["spatial_GPP", "spatial_ET", "TA40_GPP", "TA40_ET"]
CB_DIR = "cb_GPP"
STAGE03_COLS = ["site_id", "date", "y", "lo_A1", "hi_A1", "lo_A4", "hi_A4", "lo_A9", "hi_A9"]
STAGE02_COLS = ["site_id", "date", "y", "role", "qrf_q05", "qrf_q95"]
CB_COLS = ["site_id", "date", "y", "lo_rule", "hi_rule", "empty_rule", "lo_wm", "hi_wm", "empty_wm", "qrf_q05", "qrf_q95"]
SITES_COLS = ["site_id", "tower_lat", "tower_lon", "split_spatial", "split_TA40"]
OWN_FILES = ["a0_floor.csv", "a0_towers.csv", "a1_distribution.csv", "a1_towers.csv", "a3_direction_towers.csv",
             "a3_direction_summary.csv", "a3_productive.csv", "a3_productive_towers.csv"]


def die(msg):
    print("FAIL " + msg, flush=True)
    sys.exit(1)


def need_cols(df, cols, where):
    miss = [c for c in cols if c not in df.columns]
    print(f"PREFLIGHT {where}: {len(df)} rows, columns found {list(df.columns)}", flush=True)
    if miss:
        die(f"{where} lacks expected columns {miss}")


def clean(o):
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (float, np.floating)):
        f = float(o)
        return f if np.isfinite(f) else str(f)
    return o


def arm_frame(d, lo, hi, empty=None):
    x = pd.DataFrame({"site_id": d["site_id"].to_numpy(), "date": d["date"].to_numpy(), "y": d["y"].to_numpy(float),
                      "lo": np.asarray(lo, float), "hi": np.asarray(hi, float)})
    if empty is not None:
        x["empty"] = np.asarray(empty, bool)
    return x


def loto_frame(calib):
    """Calibration towers under the leave-one-tower-out global CQR threshold (site-equal, the other towers' all-day scores)."""
    lo = np.minimum(calib["qrf_q05"].to_numpy(float), calib["qrf_q95"].to_numpy(float))
    hi = np.maximum(calib["qrf_q05"].to_numpy(float), calib["qrf_q95"].to_numpy(float))
    sc = cf.cqr_scores(calib["y"].to_numpy(float), lo, hi)
    g = calib["site_id"].to_numpy()
    qlo, qhi = np.empty(len(calib)), np.empty(len(calib))
    for s in np.unique(g):
        m = g == s
        q = cf.calibrate(sc[~m], g[~m], fs.ALPHA, "site_equal")
        qlo[m], qhi[m] = lo[m] - q, hi[m] + q
    return arm_frame(calib, qlo, qhi), lo, hi


def analyse(arms, centers, cmap, n_sim, n_boot, seed, out, loto_arm=None):
    """arms: name -> day frame; centers: name -> per-day predicted centre. Writes the eight tables to `out`."""
    out.mkdir(parents=True, exist_ok=True)
    a0t, a0s, a1t, a1s, a3t, a3s, pt, ps = [], [], [], [], [], [], [], []
    for name, d in arms.items():
        t0 = time.time()
        is_loto = name == loto_arm
        if not is_loto:
            t = fs.noise_floor_towers(d, n_sim, seed)
            a0t.append(t.assign(arm=name))
            a0s.append({"arm": name, **fs.noise_floor_summary(t)})
            tc = fs.tower_coverage(d)
            a1t.append(tc.assign(arm=name))
            a1s.append({"arm": name, **fs.failure_distribution(tc, cmap)})
        dt = fs.direction_towers(d, centers[name])
        a3t.append(dt.assign(arm=name))
        a3s.append({"arm": name, **fs.direction_summary(dt)})
        p = fs.productive_towers(d, centers[name])
        pt.append(p.assign(arm=name))
        ps.append({"arm": name, **fs.productive_summary(p, n_boot, seed)})
        print(f"  arm {name}: {d['site_id'].nunique()} towers, {len(d)} days, {time.time() - t0:.1f}s", flush=True)
    pd.concat(a0t).to_csv(out / "a0_towers.csv", index=False) if a0t else None
    for rows, nm in ((a0s, "a0_floor"), (a1s, "a1_distribution"), (a3s, "a3_direction_summary"), (ps, "a3_productive")):
        if rows:
            pd.DataFrame(rows).to_csv(out / f"{nm}.csv", index=False)
    for parts, nm in ((a1t, "a1_towers"), (a3t, "a3_direction_towers"), (pt, "a3_productive_towers")):
        if parts:
            pd.concat(parts, ignore_index=True).to_csv(out / f"{nm}.csv", index=False)


def cb_calibration(dry, root, models_dir, allow_smoke):
    """CarbonBench calibration rows (site_id, y, qrf_q05, qrf_q95) exactly as 05c builds them (load_fits + prep); DRY reads a fixture."""
    if dry:
        return pd.read_parquet(Path(models_dir) / "GPP_calib_fixture.parquet")
    spec = importlib.util.spec_from_file_location("stage05c", HERE / "stages" / "05c_cb_test.py")
    m05 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m05)
    calib_all, _, _ = m05.load_fits(models_dir, "GPP", allow_smoke)
    return m05.prep(calib_all)


def main():
    t_start = time.time()
    dry = os.environ.get("FC_DRY", "0") == "1"
    force = os.environ.get("FC_FORCE", "0") == "1"
    seed = int(os.environ.get("FC_SEED", "0"))
    n_sim = int(os.environ.get("FC_N_SIM", "2000"))
    n_boot = int(os.environ.get("FC_N_BOOT", "4000"))
    allow_smoke = os.environ.get("FC_ALLOW_SMOKE", "0") == "1"
    if dry:
        root = Path(os.environ.get("FC_ROOT", str(HERE)))
        out_root = Path(os.environ.get("FC_OUT_ROOT", str(root / "runs" / "stage06_dry")))
        in_root = out_root / "_fixture"
        if in_root.exists():
            shutil.rmtree(in_root)
        import make_fixture_06a
        make_fixture_06a.build(in_root, seed=seed)
        n_sim = int(os.environ.get("FC_N_SIM", "200"))
        n_boot = int(os.environ.get("FC_N_BOOT", "500"))
    else:
        root = Path(os.environ.get("FC_ROOT", "."))
        out_root = Path(os.environ.get("FC_OUT_ROOT", str(root / "runs" / "stage06")))
        in_root = root
    s03 = Path(os.environ.get("FC_STAGE03", str(in_root / "runs" / "stage03")))
    s02 = Path(os.environ.get("FC_STAGE02", str(in_root / "runs" / "stage02")))
    sites_p = Path(os.environ.get("FC_SITES", str(in_root / "data" / "daily" / "sites.csv")))
    cb_int = Path(os.environ.get("FC_CB_INT", str(in_root / "runs" / "stage05c_cb_test" / "GPP" / "intervals.parquet")))
    cb_audit = Path(os.environ.get("FC_CB_AUDIT", str(in_root / "runs" / "stage05a_cb_audit")))
    cb_models = Path(os.environ.get("FC_CB_MODELS", str(in_root / "runs" / "stage05b_cb_models")))
    print(f"PREFLIGHT stage 06a root={root} in_root={in_root} out={out_root} stage03={s03} stage02={s02} sites={sites_p} cb_int={cb_int} "
          f"cb_audit={cb_audit} cb_models={cb_models} n_sim={n_sim} n_boot={n_boot} seed={seed} dry={dry} force={force}", flush=True)
    # Only 06a's own files count as a clash: stage 06b writes its a2/a4 tables into the same cell folders.
    targets = [out_root / c / f for c in CELLS + [CB_DIR] for f in OWN_FILES]
    clash = [str(p) for p in targets + [out_root / "manifest.json"] if p.exists()]
    if clash and not force:
        die(f"{clash[0]} exists (and {len(clash) - 1} more); refusing to overwrite without FC_FORCE=1")
    out_root.mkdir(parents=True, exist_ok=True)

    sites = pd.read_csv(sites_p)
    need_cols(sites, SITES_COLS, str(sites_p))
    md5, timings, counts = {str(sites_p): cb.file_md5(sites_p)}, {}, {}

    for cell in CELLS:
        t0 = time.time()
        split = cell.split("_")[0]
        pi, pp = s03 / cell / "intervals.parquet", s02 / cell / "preds.parquet"
        for p in (pi, pp):
            if not p.exists():
                die(f"missing input {p}")
        iv, pr = pd.read_parquet(pi), pd.read_parquet(pp)
        need_cols(iv, STAGE03_COLS, str(pi))
        need_cols(pr, STAGE02_COLS, str(pp))
        md5[str(pi)], md5[str(pp)] = cb.file_md5(pi), cb.file_md5(pp)
        test_ids = sorted(iv["site_id"].unique())
        sp = sites.loc[sites[f"split_{split}"] == "test", "site_id"]
        if set(sp) != set(test_ids):
            die(f"{cell}: intervals towers differ from sites.csv split_{split}=='test' ({len(test_ids)} vs {len(sp)})")
        cmap = ct.geo_clusters(sites, test_ids, 50.0)
        calib = pr[pr["role"] == "calib"].reset_index(drop=True)
        loto, qlo, qhi = loto_frame(calib)
        arms = {"A9": arm_frame(iv, iv["lo_A9"], iv["hi_A9"]), "A4": arm_frame(iv, iv["lo_A4"], iv["hi_A4"]), "LOTO": loto}
        cen_t = ((iv["lo_A1"] + iv["hi_A1"]) / 2).to_numpy(float)
        centers = {"A9": cen_t, "A4": cen_t, "LOTO": (qlo + qhi) / 2}
        print(f"CELL {cell}: {len(test_ids)} test towers, {calib['site_id'].nunique()} calibration towers, "
              f"{len(set(cmap.values()))} clusters", flush=True)
        analyse(arms, centers, cmap, n_sim, n_boot, seed, out_root / cell, loto_arm="LOTO")
        counts[cell] = {"test_towers": len(test_ids), "calibration_towers": int(calib["site_id"].nunique()),
                        "test_days": int(len(iv)), "clusters": len(set(cmap.values()))}
        timings[cell] = time.time() - t0

    # ---- CarbonBench GPP
    t0 = time.time()
    if not cb_int.exists():
        die(f"missing input {cb_int}")
    cbi = pd.read_parquet(cb_int)
    need_cols(cbi, CB_COLS, str(cb_int))
    md5[str(cb_int)] = cb.file_md5(cb_int)
    sa = pd.read_csv(cb_audit / "sites.csv")
    need_cols(sa, ["site", "lat", "lon", "role"], str(cb_audit / "sites.csv"))
    md5[str(cb_audit / "sites.csv")] = cb.file_md5(cb_audit / "sites.csv")
    sites_cb = sa.rename(columns={"site": "site_id", "lat": "tower_lat", "lon": "tower_lon"})[["site_id", "tower_lat", "tower_lon"]]
    test_ids = sorted(sa.loc[sa["role"] == "test", "site"])
    if set(test_ids) != set(cbi["site_id"]):
        die(f"CarbonBench intervals towers differ from the audit's test list ({cbi['site_id'].nunique()} vs {len(test_ids)})")
    cmap = ct.geo_clusters(sites_cb, test_ids, 50.0)
    calib_cb = cb_calibration(dry, root, cb_models, allow_smoke)
    need_cols(calib_cb, ["site_id", "y", "qrf_q05", "qrf_q95"], "CarbonBench calibration rows")
    test_in = cbi[["site_id", "date", "y", "qrf_q05", "qrf_q95"]].copy()
    _, q0 = cbtest.g0_control(calib_cb, test_in)
    lo_q, hi_q = np.minimum(cbi["qrf_q05"], cbi["qrf_q95"]).to_numpy(float), np.maximum(cbi["qrf_q05"], cbi["qrf_q95"]).to_numpy(float)
    g0lo, g0hi = cf.cqr_interval(lo_q, hi_q, q0)
    arms = {"G0": arm_frame(cbi, g0lo, g0hi), "rule": arm_frame(cbi, cbi["lo_rule"], cbi["hi_rule"], cbi["empty_rule"]),
            "wm": arm_frame(cbi, cbi["lo_wm"], cbi["hi_wm"], cbi["empty_wm"])}
    cen = (lo_q + hi_q) / 2
    print(f"CELL {CB_DIR}: {len(test_ids)} test towers, G0 q={q0:.6f}, {len(set(cmap.values()))} clusters", flush=True)
    analyse(arms, {k: cen for k in arms}, cmap, n_sim, n_boot, seed, out_root / CB_DIR)
    counts[CB_DIR] = {"test_towers": len(test_ids), "calibration_towers": int(calib_cb["site_id"].nunique()), "test_days": int(len(cbi)),
                      "clusters": len(set(cmap.values())), "g0_q": float(q0)}
    timings[CB_DIR] = time.time() - t0
    timings["total"] = time.time() - t_start
    man = {"stage": "06a", "analyses": ["A0", "A1", "A3"], "written": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "dry": dry, "inputs_md5": md5, "counts": counts, "seed": seed, "n_sim": n_sim, "n_boot": n_boot,
           "alpha": fs.ALPHA, "cluster_radius_km": 50.0, "timings_s": timings}
    (out_root / "manifest.json").write_text(json.dumps(clean(man), indent=1))
    print(f"DONE wrote {out_root} in {timings['total']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
