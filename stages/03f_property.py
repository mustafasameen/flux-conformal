"""Stage 03f-A: property check on the calibration towers only; no held-out tower is read.

Runs all four cells in one process and prints the registered verdict lines (P1, P2) at the end.
Inputs: runs/stage02/<cell>/preds.parquet (role == calib rows only), data/daily/sites.csv, data/daily_emb_<scenario>,
data/daily/daily.parquet (driver columns). Output: runs/stage03f_A/<cell>/{rules.csv, per_tower.csv}, manifest.json, read.txt.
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

TASKS = [("spatial", "GPP"), ("spatial", "ET"), ("TA40", "GPP"), ("TA40", "ET")]


def _md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _dist_matrix(V):
    X = np.asarray(V, float)
    sq = (X ** 2).sum(axis=1)
    D2 = np.maximum(0.0, sq[:, None] + sq[None, :] - 2 * X @ X.T)
    return np.sqrt(D2)


def run_cell(root, scenario, target, sites, drivers, out_root, n_boot, lc, pr, ct, only_rules=None):
    cell = f"{scenario}_{target}"
    pp = root / f"runs/stage02/{cell}/preds.parquet"
    preds = pd.read_parquet(pp, columns=["site_id", "role", "y", "qrf_q05", "qrf_q95"])
    calib = preds[preds["role"] == "calib"].reset_index(drop=True)
    del preds
    lo, hi = ct._raw("qrf_q05", "qrf_q95", calib)
    s = np.maximum(lo - calib["y"].to_numpy(float), calib["y"].to_numpy(float) - hi)
    T = pr.CalTowers(calib["site_id"].to_numpy(), s, hi - lo)
    cal_sites = list(T.ids)
    print(f"CELL {cell} input={pp} md5={_md5(pp)} calib_rows={len(calib)} towers={T.K}", flush=True)

    emb_dir = root / f"data/daily_emb_{scenario}"
    emb = pd.read_parquet(emb_dir / "daily.parquet", columns=["site_id"] + lc.PC_COLS)
    missing = json.loads((emb_dir / "manifest.json").read_text()).get("stage04b", {}).get("missing_pairs", [])
    vecs, einfo = lc.scenario_vectors(emb, missing, drivers, cal_sites)
    filled = {}
    for k in list(vecs):
        vecs[k], filled[k] = lc.fill_calibration(vecs[k], cal_sites)
        vecs[k] = vecs[k].loc[cal_sites]
    coords = sites.loc[cal_sites, ["tower_lat", "tower_lon"]].to_numpy(float)
    Dgeo = ct._haversine_km(coords[:, None, 0], coords[:, None, 1], coords[None, :, 0], coords[None, :, 1])
    spaces = {"geo": Dgeo, "E": _dist_matrix(vecs["E"]), "C": _dist_matrix(vecs["C"]), "S": _dist_matrix(vecs["S"])}

    q0, i0 = pr.rule_g0(T)
    rules = {"G0": (q0, i0)}
    for sp, D in spaces.items():
        for k in pr.KNN:
            rules[f"{sp}_k{k}"] = None
        for t in pr.ESS_T:
            rules[f"{sp}_ess{t}"] = None
    rules["QR_E"] = None
    rules["QR_C"] = None
    if only_rules:
        rules = {k: v for k, v in rules.items() if k in only_rules or k == "G0"}
    rows, per = [], []
    for name in rules:
        t0 = time.time()
        if name == "G0":
            q, info = q0, i0
        elif name.startswith("QR_"):
            Phi = vecs["E"][lc.PC_COLS[:3]].to_numpy(float) if name == "QR_E" else vecs["C"].to_numpy(float)
            q, info = pr.rule_qr(T, Phi)
        else:
            sp, st = name.split("_")
            strength = ("knn", int(st[1:])) if st.startswith("k") else ("ess", int(st[3:]))
            q, info = pr.rule_kernel(T, spaces[sp], strength)
        res, qf, cov, cov_wm = pr.evaluate_rule(T, q, q0, n_boot=n_boot, seed=0)
        res.update({"rule": name, **{f"info_{k}": v for k, v in info.items()}, "secs": round(time.time() - t0, 1)})
        rows.append(res)
        per.append(pd.DataFrame({"rule": name, "site_id": cal_sites, "q_hat": qf, "q_own": T.q_own, "coverage": cov,
                                 "coverage_wm": cov_wm, "n_days": T.N}))
        print(f"RULE {cell} {name:10s} rho={res['rho']:+.3f} [{res['rho_lo']:+.3f},{res['rho_hi']:+.3f}] "
              f"D={res['D_rule']:.4f} D_wm={res['D_wm']:.4f} contrast={res['contrast']:+.4f} "
              f"[{res['con_lo']:+.4f},{res['con_hi']:+.4f}] width={res['mean_width']:.4f} wm_err={res['wm_abs_err']:.1e} "
              f"fallback={res['n_fallback']} pass={res['pass']} {info} t={res['secs']}s", flush=True)
    out = out_root / cell
    out.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / "rules.csv", index=False)
    pd.concat(per).to_csv(out / "per_tower.csv", index=False)
    return cell, df, {"input": str(pp), "input_md5": _md5(pp), "calib_rows": int(len(calib)), "towers": int(T.K),
                      "calibration_zero_filled": filled, "emb_info": einfo}


def main():
    root = Path(os.environ.get("FC_ROOT", "."))
    sys.path.insert(0, str(root / "src"))
    from fluxcp import controls as ct
    from fluxcp import locality as lc
    from fluxcp import property as pr
    out_root = Path(os.environ.get("FC_OUT_ROOT", str(root / "runs/stage03f_A")))
    n_boot = int(os.environ.get("FC_N_BOOT", "4000"))
    only_cells = os.environ.get("FC_ONLY_CELLS", "")
    only_rules = [r for r in os.environ.get("FC_ONLY_RULES", "").split(":") if r]
    print(f"== stage 03f-A == root={root} out={out_root} n_boot={n_boot} cells={only_cells or 'all'} "
          f"rules={only_rules or 'all'} start={time.strftime('%Y-%m-%dT%H:%M:%S%z')}", flush=True)
    sites = pd.read_csv(root / "data/daily/sites.csv").drop_duplicates("site_id").set_index("site_id")
    drivers = pd.read_parquet(root / "data/daily/daily.parquet", columns=["site_id"] + lc.DRIVER_COLS)
    man, allres = {"design": "03f-A", "n_boot": n_boot, "cells": {}}, {}
    for sc, tg in TASKS:
        if only_cells and f"{sc}_{tg}" not in only_cells.split(":"):
            continue
        cell, df, info = run_cell(root, sc, tg, sites, drivers, out_root, n_boot, lc, pr, ct, only_rules)
        man["cells"][cell] = info
        allres[cell] = df
    out_root.mkdir(parents=True, exist_ok=True)
    man["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    (out_root / "manifest.json").write_text(json.dumps(man, indent=1, default=str))
    # registered verdicts
    lines = []
    if "spatial_GPP" in allres:
        d = allres["spatial_GPP"]
        ok = d[(~d["rule"].str.startswith("S_")) & (d["rule"] != "G0") & d["pass"]]
        lines.append(f"P1 (spatial GPP, some non-S rule passes): {'PASS' if len(ok) else 'FAIL'}; passing: "
                     f"{', '.join(ok['rule']) if len(ok) else 'none'}")
        if len(ok):
            best = ok.sort_values(["contrast", "rho"], ascending=[True, False]).iloc[0]
            lines.append(f"STEP-B SELECTION (registered rule): {best['rule']} contrast={best['contrast']:+.4f} rho={best['rho']:+.3f}")
    s_pass = [(c, r) for c, d in allres.items() for r in d.loc[d["rule"].str.startswith("S_") & d["pass"], "rule"]]
    lines.append(f"P2 (no shuffled rule passes in any cell): {'PASS' if not s_pass else 'FAIL ' + str(s_pass)}")
    for c, d in allres.items():
        lines.append(f"P3 {c}: passing rules: {', '.join(d.loc[d['pass'], 'rule']) or 'none'}")
    txt = "\n".join(lines)
    print(txt, flush=True)
    (out_root / "read.txt").write_text(txt + "\n")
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
