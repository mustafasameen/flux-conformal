"""Stage 06c: carbon-water joint failure (J) and persistence of the error's sign (S). Calibration towers only;
nothing here changes an interval and no held-out tower is selected on.

Inputs per cell (spatial_GPP, spatial_ET, TA40_GPP, TA40_ET): runs/stage02/<cell>/preds.parquet (role == calib; a date column is
detected), runs/stage03f_A/<cell>/per_tower.csv (rule G0), data/daily/sites.csv (50-km clusters).
Outputs under <out> (default runs/stage06): <cell>/s_towers.csv, <cell>/s_stats.csv, <split>_joint/j_towers.csv, <split>_joint/j_stats.csv,
manifest_06c.json.
Env: FC_ROOT, FC_OUT_ROOT, FC_N_BOOT (4000; 200 in DRY), FC_FORCE=1 to overwrite, FC_DRY=1 (fixture under runs/stage06c_dry/fixture,
outputs in runs/stage06c_dry), FC_ONLY_SPLITS (e.g. spatial:TA40).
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
from fluxcp import joint_sign as js  # noqa: E402
from fluxcp import persist as ps  # noqa: E402

SPLITS = ["spatial", "TA40"]
FLUXES = ["GPP", "ET"]
CELL_FILES = ["s_towers.csv", "s_stats.csv"]
SPLIT_FILES = ["j_towers.csv", "j_stats.csv"]
MANIFEST = "manifest_06c.json"
DATE_CANDIDATES = ["date", "Date", "DATE", "time", "TIMESTAMP", "timestamp", "datetime", "day"]
MIN_MISSES = 10
CHECK_TOL = 1e-9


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
    raise SystemExit(f"FAIL no date column in {path}; columns: {names}. S needs calendar dates.")


def parse_dates(col):
    if np.issubdtype(col.dtype, np.number):
        return pd.to_datetime(col.astype("int64").astype(str), format="%Y%m%d")
    return pd.to_datetime(col)


def rho_row(base, a, b, n_boot, codes):
    r = ps.spearman_boot(a, b, n_boot, 0, codes)
    row = {**base, "n": r["n"], "est": r["rho"], "lo": r["lo"], "hi": r["hi"], "clo": r["clo"], "chi": r["chi"]}
    row["reading"] = ps.reading(r["rho"], r["lo"], r["hi"]) if r["n"] >= 5 else "n_too_small"
    return row


def run_cell(root, cell, sites, out_root, n_boot):
    t0 = time.time()
    out = out_root / cell
    out.mkdir(parents=True, exist_ok=True)
    pp = root / f"runs/stage02/{cell}/preds.parquet"
    dcol, names = detect_date_col(pp)
    print(f"PREFLIGHT {cell} preds={pp} columns={names} date_column={dcol}", flush=True)
    preds = pd.read_parquet(pp, columns=["site_id", "role", "y", "qrf_q05", "qrf_q50", "qrf_q95", dcol])
    calib = preds[preds["role"] == "calib"].reset_index(drop=True)
    del preds
    lo, hi = ct._raw("qrf_q05", "qrf_q95", calib)
    y = calib["y"].to_numpy(float)
    q50 = calib["qrf_q50"].to_numpy(float)
    s = np.maximum(lo - y, y - hi)
    site = calib["site_id"].to_numpy()
    dates = parse_dates(calib[dcol])
    d = pd.DataFrame({"site": site, "yr": dates.dt.year.to_numpy(), "mo": dates.dt.month.to_numpy(), "s": s, "y": y, "lo": lo, "hi": hi,
                      "q50": q50})
    groups = {k: g for k, g in d.groupby("site", sort=True)}
    ids = sorted(groups)
    print(f"CELL {cell} calib_rows={len(calib)} towers={len(ids)} dates {dates.min().date()}..{dates.max().date()}", flush=True)

    pt = pd.read_csv(root / f"runs/stage03f_A/{cell}/per_tower.csv")
    g0 = pt[pt.rule == "G0"].set_index("site_id").loc[ids]
    q_g0 = g0["q_hat"].to_numpy(float)
    scores = [groups[k]["s"].to_numpy() for k in ids]
    cov_chk = float(np.max(np.abs(ps.cov_by_threshold(scores, q_g0) - g0["coverage"].to_numpy(float))))
    print(f"CHECK {cell} max |recomputed - per_tower.csv G0 coverage| = {cov_chk:.2e}", flush=True)

    rows = []
    for i, sid in enumerate(ids):
        g = groups[sid]
        B = ps.make_blocks(g["yr"].to_numpy(), g["mo"].to_numpy(), g["s"].to_numpy())
        qk = ps.keep_quarters(B)
        c = q_g0[i]
        summ = ps.tower_summary(B, c, qk)
        resid = (g["y"] - g["q50"]).to_numpy()
        wid = (g["hi"] - g["lo"]).to_numpy()
        row = {"site_id": sid, "threshold_G0": c, **summ,
               "cov_all": js.coverage_c(g["s"], c), "cov_all_per_tower_csv": float(g0["coverage"].iloc[i]),
               "q_own_all": js.q_own(g["s"]), "mean_raw_width": js.mean_raw_width(wid)}
        row["relq_all"] = row["q_own_all"] / row["mean_raw_width"]
        for blk, name in ((0, "early"), (1, "late")):
            row[f"b_{name}_std"] = js.rel_bias(B, resid, wid, blk, qk)
            na, nb, u = js.upper_share(B, g["y"], g["lo"], g["hi"], c, blk, qk)
            row[f"n_above_{name}"], row[f"n_below_{name}"], row[f"u_{name}"] = na, nb, u
        for md in ps.MIN_DAYS_GRID:
            row[f"elig_std_{md}"] = ps.eligible(summ, md, True)
        rows.append(row)
    tab = pd.DataFrame(rows)
    tab["cluster"] = pd.Series(ids).map(ct.geo_clusters(sites.reset_index(), ids, 50.0)).to_numpy()

    # CHECK against stage 06b's A2 table (same blocks, quarters and G0 threshold)
    a2 = root / f"runs/stage06/{cell}/a2_blocks_towers.csv"
    a2_diff, a2_n = None, 0
    if a2.exists():
        A = pd.read_csv(a2)
        A = A[A["population"] == "calib"].set_index("site_id")
        common = [k for k in ids if k in A.index]
        mine = tab.set_index("site_id").loc[common, "cov_early_std"].to_numpy(float)
        theirs = A.loc[common, "cov_early_std"].to_numpy(float)
        bad = np.isnan(mine) != np.isnan(theirs)
        both = ~np.isnan(mine) & ~np.isnan(theirs)
        a2_n = len(common)
        a2_diff = float("inf") if bad.any() else (float(np.max(np.abs(mine[both] - theirs[both]))) if both.any() else 0.0)
        print(f"CHECK {cell} vs a2_blocks_towers.csv cov_early_std: towers={a2_n} max |diff| = {a2_diff:.2e}", flush=True)
        if a2_diff > CHECK_TOL:
            raise SystemExit(f"FAIL {cell}: cov_early_std differs from stage 06b A2 table by {a2_diff:.3e} (> {CHECK_TOL}); blocks are not A2's")
    else:
        print(f"CHECK {cell} a2_blocks_towers.csv not found at {a2}; A2 cross-check skipped", flush=True)
    if cov_chk > CHECK_TOL:
        raise SystemExit(f"FAIL {cell}: recomputed G0 coverage differs from per_tower.csv by {cov_chk:.3e}")
    tab.to_csv(out / "s_towers.csv", index=False)

    stats = []
    for md in ps.MIN_DAYS_GRID:
        m = tab[f"elig_std_{md}"].to_numpy()
        t = tab[m]
        codes = pd.factorize(t["cluster"])[0]
        base = {"stat": "S1_relbias_rho", "min_days": md}
        stats.append(rho_row(base, t["b_early_std"], t["b_late_std"], n_boot, codes))
        m2 = (t["n_above_early"] + t["n_below_early"] >= MIN_MISSES) & (t["n_above_late"] + t["n_below_late"] >= MIN_MISSES)
        t2 = t[m2.to_numpy()]
        codes2 = pd.factorize(t2["cluster"])[0]
        stats.append(rho_row({"stat": "S2_upper_share_rho", "min_days": md}, t2["u_early"], t2["u_late"], n_boot, codes2))
        est, n = js.same_side_share(t2["u_early"], t2["u_late"])
        k = int(round(est * n)) if n else 0
        from scipy.stats import binomtest
        p = float(binomtest(k, n, 0.5).pvalue) if n else float("nan")
        stats.append({"stat": "S2_same_side_share", "min_days": md, "n": n, "est": est,
                      "reading": f"share vs 0.5: {k}/{n}, two-sided binomial p={p:.4f}" if n else "n_too_small"})
    pd.DataFrame(stats).to_csv(out / "s_stats.csv", index=False)
    n_elig = {f"std_{md}": int(tab[f"elig_std_{md}"].sum()) for md in ps.MIN_DAYS_GRID}
    print(f"DONE {cell} towers={len(ids)} eligible={n_elig} t={time.time() - t0:.1f}s", flush=True)
    info = {"towers": len(ids), "eligible": n_elig, "g0_coverage_maxdiff": cov_chk, "a2_cov_early_std_maxdiff": a2_diff,
            "a2_towers_compared": a2_n, "date_column": dcol, "seconds": round(time.time() - t0, 1)}
    return tab, info


def run_split(split, tg, te, out_root, n_boot):
    t0 = time.time()
    out = out_root / f"{split}_joint"
    out.mkdir(parents=True, exist_ok=True)
    G, E = tg.set_index("site_id"), te.set_index("site_id")
    ids = sorted(set(G.index) & set(E.index))
    G, E = G.loc[ids], E.loc[ids]
    J = pd.DataFrame({"site_id": ids, "cluster": G["cluster"].to_numpy(), "cov_gpp": G["cov_all_per_tower_csv"].to_numpy(),
                      "cov_et": E["cov_all_per_tower_csv"].to_numpy(), "relq_gpp": G["relq_all"].to_numpy(),
                      "relq_et": E["relq_all"].to_numpy()})
    for tag, X in (("gpp", G), ("et", E)):
        J[f"cov_early_std_{tag}"] = X["cov_early_std"].to_numpy()
        J[f"cov_late_std_{tag}"] = X["cov_late_std"].to_numpy()
        for md in ps.MIN_DAYS_GRID:
            J[f"elig_std_{md}_{tag}"] = X[f"elig_std_{md}"].to_numpy()
    codes = pd.factorize(J["cluster"])[0]
    rows = [rho_row({"stat": "J1_cov_rho", "min_days": ""}, J.cov_gpp, J.cov_et, n_boot, codes),
            rho_row({"stat": "J1b_relq_rho", "min_days": ""}, J.relq_gpp, J.relq_et, n_boot, codes)]
    for md in ps.MIN_DAYS_GRID:
        m = (J[f"elig_std_{md}_gpp"] & J[f"elig_std_{md}_et"]).to_numpy()
        t = J[m]
        cd = pd.factorize(t["cluster"])[0]
        for name, a, b in (("J2_gpp_early_vs_et_late", "cov_early_std_gpp", "cov_late_std_et"),
                           ("J2_et_early_vs_gpp_late", "cov_early_std_et", "cov_late_std_gpp"),
                           ("J2_ref_gpp_early_vs_gpp_late", "cov_early_std_gpp", "cov_late_std_gpp"),
                           ("J2_ref_et_early_vs_et_late", "cov_early_std_et", "cov_late_std_et")):
            rows.append(rho_row({"stat": name, "min_days": md}, t[a], t[b], n_boot, cd))
    w = js.worst_quartile_overlap(J.cov_gpp, J.cov_et, n_boot, 0)
    rows.append({"stat": "J3_worst_quartile_overlap", "min_days": "", "n": w["n"], "est": w["est"], "lo": w["lo"], "hi": w["hi"],
                 "expected": w["expected"], "reading": f"expected under independence {w['expected']:.2f}"})
    J.to_csv(out / "j_towers.csv", index=False)
    pd.DataFrame(rows).to_csv(out / "j_stats.csv", index=False)
    print(f"DONE {split}_joint paired_towers={len(ids)} t={time.time() - t0:.1f}s", flush=True)
    return {"paired_towers": len(ids), "seconds": round(time.time() - t0, 1)}


def main():
    dry = os.environ.get("FC_DRY", "0") == "1"
    root = Path(os.environ.get("FC_ROOT", "."))
    n_boot = int(os.environ.get("FC_N_BOOT", "200" if dry else "4000"))
    force = os.environ.get("FC_FORCE", "0") == "1"
    only = [c for c in os.environ.get("FC_ONLY_SPLITS", "").split(":") if c]
    splits = [sp for sp in SPLITS if not only or sp in only]
    if dry:
        out_root = root / "runs/stage06c_dry"
        data_root = out_root / "fixture"
    else:
        out_root = Path(os.environ.get("FC_OUT_ROOT", str(root / "runs/stage06")))
        data_root = root
    cells = [f"{sp}_{fx}" for sp in splits for fx in FLUXES]
    print(f"PREFLIGHT stage 06c root={root} data={data_root} out={out_root} n_boot={n_boot} dry={dry} force={force} cells={cells} "
          f"start={time.strftime('%Y-%m-%dT%H:%M:%S%z')}", flush=True)
    planned = [out_root / c / f for c in cells for f in CELL_FILES] + [out_root / f"{sp}_joint" / f for sp in splits for f in SPLIT_FILES] \
        + [out_root / MANIFEST]
    existing = [str(p) for p in planned if p.exists()]
    if existing and not force:
        raise SystemExit(f"FAIL {existing} exist; refusing to overwrite (FC_FORCE=1)")
    if dry:
        sys.path.insert(0, str(CODE / "tools"))
        from make_fixture_06c import make
        make(data_root)
    sites = pd.read_csv(data_root / "data/daily/sites.csv").drop_duplicates("site_id").set_index("site_id")
    t0 = time.time()
    tabs, cell_info, split_info, inputs = {}, {}, {}, {}
    for cell in cells:
        tabs[cell], cell_info[cell] = run_cell(data_root, cell, sites, out_root, n_boot)
        for p in (data_root / f"runs/stage02/{cell}/preds.parquet", data_root / f"runs/stage03f_A/{cell}/per_tower.csv"):
            inputs[str(p.relative_to(data_root))] = md5(p)
        a2 = data_root / f"runs/stage06/{cell}/a2_blocks_towers.csv"
        if a2.exists():
            inputs[str(a2.relative_to(data_root))] = md5(a2)
    inputs["data/daily/sites.csv"] = md5(data_root / "data/daily/sites.csv")
    for sp in splits:
        split_info[sp] = run_split(sp, tabs[f"{sp}_GPP"], tabs[f"{sp}_ET"], out_root, n_boot)
    man = {"design": "06c", "n_boot": n_boot, "seeds": {"bootstrap": 0, "cluster": 1, "worst_quartile": 0}, "dry": dry,
           "inputs_md5": inputs, "cells": cell_info, "splits": split_info,
           "check_diffs": {c: {"g0_coverage": i["g0_coverage_maxdiff"], "a2_cov_early_std": i["a2_cov_early_std_maxdiff"]}
                           for c, i in cell_info.items()},
           "seconds": round(time.time() - t0, 1), "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    (out_root / MANIFEST).write_text(json.dumps(man, indent=1, default=str))
    print(f"DONE stage 06c cells={len(cells)} splits={len(splits)} t={man['seconds']}s", flush=True)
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
