"""Stage 06b: A2 persistence, A2b prediction of late q_own, A4 magnitude vs targeting. Calibration towers primary,
test towers (A9 intervals) supporting for A2. No held-out result is selected on; nothing here changes an interval.

Inputs: runs/stage02/<cell>/preds.parquet (role == calib; a date column is detected), runs/stage03/<cell>/intervals.parquet,
runs/stage03f_A/<cell>/{per_tower.csv,rules.csv}, data/daily/{sites.csv,daily.parquet}.
Outputs (runs/stage06/<cell>/): a2_blocks_towers.csv, a2_persistence.csv, a2b_prediction.csv, a4_targeting.csv, manifest_06b.json.
(The manifest is named manifest_06b.json so it cannot collide with stage 06a's files in the same folder.)
Env: FC_ROOT, FC_OUT_ROOT, FC_N_BOOT (4000), FC_ONLY_CELLS (a:b), FC_FORCE=1 to overwrite, FC_DRY=1 (fixture, runs/stage06_dry).
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE / "src"))
from fluxcp import controls as ct  # noqa: E402
from fluxcp import locality as lc  # noqa: E402
from fluxcp import persist as ps  # noqa: E402

CELLS = ["spatial_GPP", "spatial_ET", "TA40_GPP", "TA40_ET"]
OUT_FILES = ["a2_blocks_towers.csv", "a2_persistence.csv", "a2b_prediction.csv", "a4_targeting.csv"]
DATE_CANDIDATES = ["date", "Date", "DATE", "time", "TIMESTAMP", "timestamp", "datetime", "day"]
RULE = "C_k20"


def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def detect_date_col(path):
    import pyarrow.parquet as pq
    names = pq.ParquetFile(path).schema.names
    for c in DATE_CANDIDATES:
        if c in names:
            return c, names
    for c in names:
        if any(t in c.lower() for t in ("date", "time", "stamp")):
            return c, names
    raise SystemExit(f"FAIL no date column in {path}; columns: {names}. A2 needs calendar dates.")


def parse_dates(col):
    if np.issubdtype(col.dtype, np.number):
        return pd.to_datetime(col.astype("int64").astype(str), format="%Y%m%d")
    return pd.to_datetime(col)


def tower_frames(site, dates, s):
    """site -> (years, months, s) arrays."""
    d = pd.DataFrame({"site": site, "y": dates.dt.year.to_numpy(), "m": dates.dt.month.to_numpy(), "s": s})
    return {k: (g["y"].to_numpy(), g["m"].to_numpy(), g["s"].to_numpy()) for k, g in d.groupby("site", sort=True)}


def summaries(frames, ids, thr):
    rows, blocks = [], {}
    for i, sid in enumerate(ids):
        yr, mo, s = frames[sid]
        B = ps.make_blocks(yr, mo, s)
        q = ps.keep_quarters(B)
        blocks[sid] = (B, q)
        rows.append({"site_id": sid, "threshold": thr[i], **ps.tower_summary(B, thr[i], q)})
    return pd.DataFrame(rows), blocks


def persistence_rows(pop, tab, cl, n_boot):
    rows = []
    for var in ("std", "chr"):
        for md in ps.MIN_DAYS_GRID:
            m = tab.apply(lambda r: ps.eligible(r, md, std=(var == "std")), axis=1).to_numpy()
            t = tab[m]
            if len(t) < 5:
                rows.append({"population": pop, "variant": var, "min_days": md, "stat": "n_too_small", "n": len(t)})
                continue
            codes = pd.factorize(cl[m])[0]
            for stat, a, b in (("rho_qown", f"qown_early_{var}", f"qown_late_{var}"), ("rho_cov", f"cov_early_{var}", f"cov_late_{var}")):
                r = ps.spearman_boot(t[a], t[b], n_boot, 0, codes)
                rows.append({"population": pop, "variant": var, "min_days": md, "stat": stat, "n": r["n"], "est": r["rho"], "lo": r["lo"],
                             "hi": r["hi"], "clo": r["clo"], "chi": r["chi"],
                             "reading": ps.reading(r["rho"], r["lo"], r["hi"]) if stat == "rho_qown" else ""})
            w = ps.worst_quartile_contrast(t[f"cov_early_{var}"], t[f"cov_late_{var}"], n_boot=n_boot)
            rows.append({"population": pop, "variant": var, "min_days": md, "stat": "worst_early_quartile_late_deficit_minus_rest",
                         "n": len(t), "est": w["est"], "lo": w["lo"], "hi": w["hi"],
                         "reading": f"late deficit worst={w['late_def_worst']:.4f} rest={w['late_def_rest']:.4f}"})
    return rows


def run_cell(root, cell, sites, drivers, out_root, n_boot, force):
    t0 = time.time()
    out = out_root / cell
    out.mkdir(parents=True, exist_ok=True)
    existing = [f for f in OUT_FILES if (out / f).exists()]
    if existing and not force:
        raise SystemExit(f"FAIL {out}: {existing} exist; refusing to overwrite (FC_FORCE=1)")
    pp = root / f"runs/stage02/{cell}/preds.parquet"
    dcol, names = detect_date_col(pp)
    print(f"PREFLIGHT {cell} preds={pp} columns={names} date_column={dcol}", flush=True)
    preds = pd.read_parquet(pp, columns=["site_id", "role", "y", "qrf_q05", "qrf_q95", dcol])
    calib = preds[preds["role"] == "calib"].reset_index(drop=True)
    del preds
    lo, hi = ct._raw("qrf_q05", "qrf_q95", calib)
    y = calib["y"].to_numpy(float)
    s = np.maximum(lo - y, y - hi)
    site = calib["site_id"].to_numpy()
    dates = parse_dates(calib[dcol])
    ids = sorted(set(site))
    print(f"CELL {cell} calib_rows={len(calib)} towers={len(ids)} dates {dates.min().date()}..{dates.max().date()}", flush=True)
    frames = tower_frames(site, dates, s)
    wraw = {k: v for k, v in pd.DataFrame({"site": site, "w": hi - lo}).groupby("site")["w"]}
    wraw = [wraw[k].to_numpy() for k in ids]
    scores = [frames[k][2] for k in ids]

    pt = pd.read_csv(root / f"runs/stage03f_A/{cell}/per_tower.csv")
    rules = pd.read_csv(root / f"runs/stage03f_A/{cell}/rules.csv").set_index("rule")
    g0 = pt[pt.rule == "G0"].set_index("site_id").loc[ids]
    kr = pt[pt.rule == RULE].set_index("site_id").loc[ids]
    q_g0, q_rule, wm_c = g0["q_hat"].to_numpy(float), kr["q_hat"].to_numpy(float), float(rules.loc[RULE, "wm_c"])
    cov_chk = float(np.max(np.abs(ps.cov_by_threshold(scores, q_rule) - kr["coverage"].to_numpy(float))))
    cov_chk0 = float(np.max(np.abs(ps.cov_by_threshold(scores, q_g0) - g0["coverage"].to_numpy(float))))
    print(f"CHECK {cell} max |recomputed - per_tower.csv coverage|: {RULE} {cov_chk:.2e} G0 {cov_chk0:.2e}", flush=True)

    # ---- A2 calibration towers
    cal_tab, cal_blocks = summaries(frames, ids, q_g0)
    cal_tab.insert(0, "population", "calib")
    cmap = ct.geo_clusters(sites.reset_index(), ids, 50.0)
    cal_cl = pd.Series(ids).map(cmap).to_numpy()
    cal_tab["cluster"] = cal_cl
    # ---- A2 test towers (A9, threshold 0)
    iv = pd.read_parquet(root / f"runs/stage03/{cell}/intervals.parquet", columns=["site_id", "date", "y", "lo_A9", "hi_A9"])
    lo9, hi9 = np.minimum(iv.lo_A9, iv.hi_A9).to_numpy(float), np.maximum(iv.lo_A9, iv.hi_A9).to_numpy(float)
    s9 = np.maximum(lo9 - iv.y.to_numpy(float), iv.y.to_numpy(float) - hi9)
    tids = sorted(set(iv.site_id))
    tfr = tower_frames(iv["site_id"].to_numpy(), parse_dates(iv["date"]), s9)
    tst_tab, _ = summaries(tfr, tids, np.zeros(len(tids)))
    tst_tab.insert(0, "population", "test")
    tst_tab["cluster"] = pd.Series(tids).map(ct.geo_clusters(sites.reset_index(), tids, 50.0)).to_numpy()
    for tab in (cal_tab, tst_tab):
        for md in ps.MIN_DAYS_GRID:
            tab[f"elig_std_{md}"] = tab.apply(lambda r: ps.eligible(r, md, True), axis=1)
            tab[f"elig_chr_{md}"] = tab.apply(lambda r: ps.eligible(r, md, False), axis=1)
    pd.concat([cal_tab, tst_tab]).to_csv(out / "a2_blocks_towers.csv", index=False)
    prow = persistence_rows("calib", cal_tab, cal_cl, n_boot) + persistence_rows("test", tst_tab, tst_tab["cluster"].to_numpy(), n_boot)
    pd.DataFrame(prow).to_csv(out / "a2_persistence.csv", index=False)
    print(f"A2 done {cell} t={time.time() - t0:.1f}s", flush=True)

    # ---- A2b (calibration towers, standardised q_own)
    V = lc.zscore_nontest(lc.driver_vectors(drivers), ids)
    V, filled = lc.fill_calibration(V, ids)
    V = V.loc[ids]
    xy = sites.loc[ids, ["tower_lat", "tower_lon"]].to_numpy(float)
    Dgeo = ct._haversine_km(xy[:, None, 0], xy[:, None, 1], xy[None, :, 0], xy[None, :, 1])
    X = V.to_numpy(float)
    Dsp = np.sqrt(np.maximum(0.0, ((X[:, None, :] - X[None, :, :]) ** 2).sum(-1)))
    brow, prow_pairs = [], []
    for md in ps.MIN_DAYS_GRID:
        m = cal_tab[f"elig_std_{md}"].to_numpy()
        if m.sum() < 12:
            brow.append({"min_days": md, "section": "n_too_small", "n": int(m.sum())})
            continue
        sel = np.nonzero(m)[0]
        pred = ps.a2b_predictors(cal_tab.loc[m, "qown_early_std"].to_numpy(), Dgeo[np.ix_(sel, sel)], Dsp[np.ix_(sel, sel)])
        rows, pairs = ps.a2b_scores(cal_tab.loc[m, "qown_late_std"].to_numpy(), pred, n_boot, 0)
        brow += [{"min_days": md, "section": "predictor", **r} for r in rows] + [{"min_days": md, "section": "difference", "n": int(m.sum()), **r} for r in pairs]
    pd.DataFrame(brow).to_csv(out / "a2b_prediction.csv", index=False)
    print(f"A2b done {cell} t={time.time() - t0:.1f}s", flush=True)

    # ---- A4
    K = len(ids)
    asg, d_asg, d_id = ps.best_assignment(scores, q_rule)
    cov_rule, cov_wm, cov_asg, cov_g0 = (ps.cov_by_threshold(scores, q) for q in (q_rule, np.full(K, wm_c), asg, q_g0))
    arow = []
    for arm, cov, q in (("G0_loto", cov_g0, q_g0), (RULE, cov_rule, q_rule), ("width_matched_uniform", cov_wm, np.full(K, wm_c)),
                        ("best_reassignment", cov_asg, asg)):
        arow.append({"block": "all_days", "min_days": "", "arm": arm, "n": K, "deficit": ps.mean_deficit(cov),
                     "mean_floored_width": ps.mean_floored_width(wraw, q)})
    arow.append({"block": "all_days", "min_days": "", "arm": "assignment_identity_check", "n": K, "deficit": d_id,
                 "mean_floored_width": np.nan})
    qmap = dict(zip(ids, range(K)))
    for md in ps.MIN_DAYS_GRID:
        m = cal_tab[f"elig_std_{md}"].to_numpy()
        n = int(m.sum())
        if n < 5:
            continue
        sel = np.nonzero(m)[0]
        for arm, thr in (("own_early_q_own", cal_tab.loc[m, "qown_early_std"].to_numpy()), (RULE, q_rule[sel]),
                         ("width_matched_uniform", np.full(n, wm_c)), ("G0_loto", q_g0[sel])):
            cov = np.array([ps.block_coverage(cal_blocks[ids[i]][0], 1, thr[j], cal_blocks[ids[i]][1]) for j, i in enumerate(sel)])
            arow.append({"block": "late_std", "min_days": md, "arm": arm, "n": n, "deficit": ps.mean_deficit(cov), "mean_floored_width": np.nan})
    pd.DataFrame(arow).to_csv(out / "a4_targeting.csv", index=False)

    n_elig = {f"{pop}_{v}_{md}": int(t[f"elig_{v}_{md}"].sum()) for pop, t in (("calib", cal_tab), ("test", tst_tab))
              for v in ("std", "chr") for md in ps.MIN_DAYS_GRID}
    man = {"design": "06b", "cell": cell, "date_column": dcol, "n_boot": n_boot, "seeds": {"bootstrap": 0, "cluster": 1},
           "inputs_md5": {str(p.relative_to(root)): md5(p) for p in (pp, root / f"runs/stage03/{cell}/intervals.parquet",
                                                                     root / f"runs/stage03f_A/{cell}/per_tower.csv",
                                                                     root / f"runs/stage03f_A/{cell}/rules.csv",
                                                                     root / "data/daily/sites.csv", root / "data/daily/daily.parquet")},
           "calib_towers": K, "test_towers": len(tids), "eligible_counts": n_elig, "driver_vector_zero_filled": filled,
           "coverage_recompute_maxdiff": {RULE: cov_chk, "G0": cov_chk0}, "wm_c": wm_c, "assignment_deficit": d_asg,
           "identity_deficit": d_id, "seconds": round(time.time() - t0, 1), "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    (out / "manifest_06b.json").write_text(json.dumps(man, indent=1, default=str))
    print(f"DONE {cell} eligible={n_elig} t={man['seconds']}s", flush=True)


def main():
    dry = os.environ.get("FC_DRY", "0") == "1"
    root = Path(os.environ.get("FC_ROOT", "."))
    n_boot = int(os.environ.get("FC_N_BOOT", "200" if dry else "4000"))
    force = os.environ.get("FC_FORCE", "0") == "1"
    only = [c for c in os.environ.get("FC_ONLY_CELLS", "").split(":") if c]
    if dry:
        out_root = root / "runs/stage06_dry"
        data_root = out_root / "fixture"
        sys.path.insert(0, str(CODE / "tools"))
        from make_fixture_06b import make
        make(data_root)
    else:
        out_root = Path(os.environ.get("FC_OUT_ROOT", str(root / "runs/stage06")))
        data_root = root
    print(f"PREFLIGHT stage 06b root={root} data={data_root} out={out_root} n_boot={n_boot} dry={dry} force={force} "
          f"cells={only or CELLS} start={time.strftime('%Y-%m-%dT%H:%M:%S%z')}", flush=True)
    sites = pd.read_csv(data_root / "data/daily/sites.csv").drop_duplicates("site_id").set_index("site_id")
    drivers = pd.read_parquet(data_root / "data/daily/daily.parquet", columns=["site_id"] + lc.DRIVER_COLS)
    for cell in CELLS:
        if only and cell not in only:
            continue
        run_cell(data_root, cell, sites, drivers, out_root, n_boot, force)
    return 0


if __name__ == "__main__":
    try:
        rc = main() or 0
    except SystemExit as e:
        rc = e.code if isinstance(e.code, int) else (print(e.code) or 1)
    except BaseException:
        import traceback
        traceback.print_exc()
        rc = 1
    sys.stdout.flush()
    os._exit(rc)
