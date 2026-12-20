"""Diagnostic for the design note (not a registered read; no coverage, no responses).

How spread out are the stage-03e kernel weights over calibration towers, per test tower, in each space?
Spaces: geographic (great-circle km, as A8q), E (TESSERA, 16 z-scored PCs), C (12 z-scored drivers), S (E shuffled).
Per test tower j, with the registered kernel (beta_s = exp(-d_js^2 / (2 b_j^2)), b_j = distance to the 20th-nearest
calibration tower): Kish effective number of towers ESS = (sum beta)^2 / sum beta^2, the share of calibration weight on the
20 nearest towers, b_j / median_s d_js, max beta / mean beta, and the total-variation distance between the normalised weights
and (a) uniform weights, (b) the E weights (for S and C). Also the Spearman correlation between E-space and geographic distance.
Inputs: runs/stage02/<scenario>_GPP/preds.parquet (site_id, role only), data/daily/sites.csv, data/daily_emb_<scenario>,
data/daily/daily.parquet (driver columns). Output: runs/diag_03e_weights/{per_tower.csv, summary.csv} and printed lines.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

K_NN = 20


def haversine_km(lat0, lon0, lat, lon):
    r = 6371.0
    p0, p = np.radians(lat0), np.radians(lat)
    dphi = p - p0
    dl = np.radians(lon) - np.radians(lon0)
    a = np.sin(dphi / 2) ** 2 + np.cos(p0) * np.cos(p) * np.sin(dl / 2) ** 2
    return 2 * r * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def weight_stats(d, k_nn=K_NN):
    """Registered kernel on a distance vector d over calibration towers. Returns (beta, stats dict)."""
    d = np.asarray(d, float)
    b = float(np.sort(d)[min(k_nn, len(d)) - 1])
    beta = np.exp(-(d ** 2) / (2.0 * b ** 2)) if b > 0 else (d == 0).astype(float)
    p = beta / beta.sum()
    near = np.argsort(d, kind="stable")[:k_nn]
    u = np.full_like(p, 1.0 / len(p))
    st = {"b": b, "b_over_median_d": b / float(np.median(d)), "ess_towers": float(beta.sum() ** 2 / (beta ** 2).sum()),
          "share_top20": float(p[near].sum()), "max_over_mean": float(beta.max() / beta.mean()),
          "tv_from_uniform": float(0.5 * np.abs(p - u).sum()), "sum_beta": float(beta.sum())}
    return p, st


def tv(p, q):
    return float(0.5 * np.abs(np.asarray(p) - np.asarray(q)).sum())


def _selftest():
    rng = np.random.default_rng(0)
    # flat case: all distances equal -> ESS = K, TV from uniform 0
    p, st = weight_stats(np.ones(50))
    assert abs(st["ess_towers"] - 50) < 1e-9 and st["tv_from_uniform"] < 1e-12
    # concentrated case: 5 towers at 0, the rest far away with k_nn=5 -> b = 0 -> mass only on d == 0
    p, st = weight_stats(np.r_[np.zeros(5), np.full(45, 10.0)], k_nn=5)
    assert abs(st["ess_towers"] - 5) < 1e-9 and abs(st["share_top20"] - 1) < 1e-9
    # distance concentration: in 16 iid dims the k=20 kernel is flatter than in 2 dims
    ess = {}
    for dim in (2, 16):
        X = rng.standard_normal((168, dim))
        d = np.sqrt(((X[1:] - X[0]) ** 2).sum(axis=1))
        ess[dim] = weight_stats(d)[1]["ess_towers"]
    assert ess[16] > ess[2], ess
    print(f"SELFTEST_OK ess_2d={ess[2]:.1f} ess_16d={ess[16]:.1f} (of 167)")


def main():
    _selftest()
    if os.environ.get("FC_SELFTEST_ONLY", "0") == "1":
        return 0
    root = Path(os.environ.get("FC_ROOT", "."))
    sys.path.insert(0, str(root / "src"))
    from fluxcp import locality as lc

    daily = root / "data/daily"
    out = root / "runs/diag_03e_weights"
    out.mkdir(parents=True, exist_ok=True)
    sites = pd.read_csv(daily / "sites.csv").drop_duplicates("site_id").set_index("site_id")
    drivers = pd.read_parquet(daily / "daily.parquet", columns=["site_id"] + lc.DRIVER_COLS)
    rows = []
    for scen in ("spatial", "TA40"):
        roles = pd.read_parquet(root / f"runs/stage02/{scen}_GPP/preds.parquet", columns=["site_id", "role"]).drop_duplicates()
        cal = sorted(roles.loc[roles["role"] == "calib", "site_id"].unique())
        test = sorted(roles.loc[roles["role"] == "test", "site_id"].unique())
        emb_dir = root / f"data/daily_emb_{scen}"
        emb = pd.read_parquet(emb_dir / "daily.parquet", columns=["site_id"] + lc.PC_COLS)
        missing = json.loads((emb_dir / "manifest.json").read_text()).get("stage04b", {}).get("missing_pairs", [])
        vecs, _ = lc.scenario_vectors(emb, missing, drivers, cal)
        vecs = {k: lc.fill_calibration(v, cal)[0] for k, v in vecs.items()}
        lat, lon = sites.loc[cal, "tower_lat"].to_numpy(float), sites.loc[cal, "tower_lon"].to_numpy(float)
        print(f"SCENARIO {scen} n_calib={len(cal)} n_test={len(test)}")
        for j in test:
            dgeo = haversine_km(sites.loc[j, "tower_lat"], sites.loc[j, "tower_lon"], lat, lon)
            pw = {}
            pg, sg = weight_stats(dgeo)
            rows.append({"scenario": scen, "site_id": j, "space": "geo", **sg})
            pw["geo"] = pg
            dE = None
            for sp in ("E", "C", "S"):
                V = vecs[sp]
                if j not in V.index or not np.isfinite(V.loc[j].to_numpy(float)).all():
                    continue
                Vc = V.loc[cal].to_numpy(float)
                d = np.sqrt(((Vc - V.loc[j].to_numpy(float)) ** 2).sum(axis=1))
                p, st = weight_stats(d)
                if sp == "E":
                    dE = d
                st["tv_from_E"] = tv(p, pw["E"]) if "E" in pw else np.nan
                st["tv_from_geo"] = tv(p, pg)
                rows.append({"scenario": scen, "site_id": j, "space": sp, **st})
                pw[sp] = p
            if dE is not None:
                rho = pd.Series(dE).rank().corr(pd.Series(dgeo).rank())
                rows.append({"scenario": scen, "site_id": j, "space": "E_vs_geo", "spearman_dist": float(rho)})
    per = pd.DataFrame(rows)
    per.to_csv(out / "per_tower.csv", index=False)
    cols = ["ess_towers", "share_top20", "b_over_median_d", "max_over_mean", "tv_from_uniform", "tv_from_E", "tv_from_geo",
            "spearman_dist"]
    summ = per.groupby(["scenario", "space"])[[c for c in cols if c in per]].median().reset_index()
    summ.to_csv(out / "summary.csv", index=False)
    pd.set_option("display.width", 200)
    print("MEDIAN over test towers")
    print(summ.round(3).to_string(index=False))
    for scen, j in (("spatial", "US-Tw4"), ("spatial", "US-Sne")):
        sub = per[(per["scenario"] == scen) & (per["site_id"] == j)]
        print(f"TOWER {scen} {j}")
        print(sub[["space"] + [c for c in cols if c in sub]].round(3).to_string(index=False))
    print(f"WROTE {out}/per_tower.csv rows={len(per)}")
    return 0


if __name__ == "__main__":
    try:
        rc = main() or 0
    except SystemExit as e:
        rc = e.code if isinstance(e.code, int) else 1
    except BaseException:
        import traceback
        traceback.print_exc()
        rc = 1
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(rc)
