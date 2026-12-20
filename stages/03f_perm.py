"""Stage 03f-B: geometry-preserving permutation null for the k20 locality kernels, calibration towers only.

A draw permutes which calibration tower sits where in the rule's space (D_pi = D[pi][:, pi]); scores and own quantiles stay with
their towers, so geometry and bandwidths are preserved and only the position-score link is broken. Per draw: Spearman rho of the
leave-one-out threshold with the tower's own 90% score quantile, and the leave-one-out deficit contrast against a uniform widening
of equal mean floored width (03f-A's statistics, no bootstrap). The identity permutation must reproduce 03f-A.

One array task = one rule-cell (FC_TASK_INDEX 0..13, see TASKS). No test-tower response is read; the shuffled S space is not used.
Writes FC_OUT_ROOT/<cell>/<rule>[_noESLJu]/{perm.csv, summary.json}. FC_N_PERM draws (default 1000).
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

CELLS = [("spatial", "GPP"), ("spatial", "ET"), ("TA40", "GPP"), ("TA40", "ET")]
RULES = ["geo_k20", "E_k20", "C_k20"]
DROP_SITE = "ES-LJu"
# task index -> (scenario, target, rule, drop ES-LJu)
TASKS = [(sc, tg, r, False) for sc, tg in CELLS for r in RULES] + [("spatial", "GPP", "C_k20", True),
                                                                   ("TA40", "GPP", "C_k20", True)]


def _md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def dist_matrix(V):
    X = np.asarray(V, float)
    sq = (X ** 2).sum(axis=1)
    return np.sqrt(np.maximum(0.0, sq[:, None] + sq[None, :] - 2 * X @ X.T))


def point_stats(pr, T, D, q0, k=20):
    """03f-A's rule statistics for one distance matrix, without the bootstrap."""
    q_hat, info = pr.rule_kernel(T, D, ("knn", k))
    q = np.where(np.isfinite(q_hat), q_hat, q0)
    cov = T.coverage(q)
    c, err, _ = pr.width_matched_constant(T, q)
    cov_wm = T.coverage(np.full(T.K, c))
    d_r, d_w = pr.deficit_per_tower(cov), pr.deficit_per_tower(cov_wm)
    return {"rho": pr.spearman(q, T.q_own), "contrast": float(d_r.mean() - d_w.mean()),
            "n_fallback": int((~np.isfinite(q_hat)).sum()), "wm_abs_err": float(err)}


def permutation_test(pr, T, D, q0, n_perm, rng, k=20, log_every=50, tag=""):
    """Observed (identity) statistics, n_perm permuted draws, one-sided p-values (contrast low, rho high)."""
    obs = point_stats(pr, T, D, q0, k)
    rows, t0 = [], time.time()
    for i in range(n_perm):
        pi = rng.permutation(T.K)
        st = point_stats(pr, T, D[np.ix_(pi, pi)], q0, k)
        st["draw"] = i
        rows.append(st)
        if log_every and (i + 1) % log_every == 0:
            print(f"  {tag} draw {i + 1}/{n_perm} {(time.time() - t0) / (i + 1):.2f}s/draw", flush=True)
    perm = pd.DataFrame(rows)
    p_con = (1 + int((perm["contrast"] <= obs["contrast"]).sum())) / (n_perm + 1)
    p_rho = (1 + int((perm["rho"] >= obs["rho"]).sum())) / (n_perm + 1)
    summ = {**{f"obs_{k_}": v for k_, v in obs.items()}, "p_con": p_con, "p_rho": p_rho, "n_perm": n_perm,
            "perm_con_mean": float(perm["contrast"].mean()), "perm_con_sd": float(perm["contrast"].std(ddof=1)),
            "perm_rho_mean": float(perm["rho"].mean()), "perm_rho_sd": float(perm["rho"].std(ddof=1)),
            "perm_fallback_mean": float(perm["n_fallback"].mean()),
            "secs_per_draw": (time.time() - t0) / max(n_perm, 1)}
    return obs, perm, summ


def load_cell(root, scenario, target, sites, drivers, lc, pr, ct, drop=None):
    cell = f"{scenario}_{target}"
    pp = root / f"runs/stage02/{cell}/preds.parquet"
    preds = pd.read_parquet(pp, columns=["site_id", "role", "y", "qrf_q05", "qrf_q95"])
    calib = preds[preds["role"] == "calib"].reset_index(drop=True)
    del preds
    lo, hi = ct._raw("qrf_q05", "qrf_q95", calib)
    y = calib["y"].to_numpy(float)
    s = np.maximum(lo - y, y - hi)
    site = calib["site_id"].to_numpy()
    T_full = pr.CalTowers(site, s, hi - lo)
    cal_sites = list(T_full.ids)
    emb_dir = root / f"data/daily_emb_{scenario}"
    emb = pd.read_parquet(emb_dir / "daily.parquet", columns=["site_id"] + lc.PC_COLS)
    missing = json.loads((emb_dir / "manifest.json").read_text()).get("stage04b", {}).get("missing_pairs", [])
    vecs, _ = lc.scenario_vectors(emb, missing, drivers, cal_sites)
    for k in ("E", "C"):
        vecs[k], _ = lc.fill_calibration(vecs[k], cal_sites)
        vecs[k] = vecs[k].loc[cal_sites]
    coords = sites.loc[cal_sites, ["tower_lat", "tower_lon"]].to_numpy(float)
    Dgeo = ct._haversine_km(coords[:, None, 0], coords[:, None, 1], coords[None, :, 0], coords[None, :, 1])
    spaces = {"geo": np.asarray(Dgeo, float), "E": dist_matrix(vecs["E"]), "C": dist_matrix(vecs["C"])}
    if drop is None:
        return cell, pp, T_full, spaces
    if drop not in cal_sites:
        raise SystemExit(f"FAIL {drop} is not a calibration tower of {cell}")
    keep_rows = site != drop
    T = pr.CalTowers(site[keep_rows], s[keep_rows], (hi - lo)[keep_rows])
    ix = np.array([i for i, sid in enumerate(cal_sites) if sid != drop])
    assert list(np.asarray(cal_sites)[ix]) == list(T.ids)
    return cell, pp, T, {k: v[np.ix_(ix, ix)] for k, v in spaces.items()}


def main():
    root = Path(os.environ.get("FC_ROOT", "."))
    sys.path.insert(0, str(root / "src"))
    from fluxcp import controls as ct
    from fluxcp import locality as lc
    from fluxcp import property as pr
    task = int(os.environ.get("FC_TASK_INDEX", os.environ.get("SLURM_ARRAY_TASK_ID", "0")))
    n_perm = int(os.environ.get("FC_N_PERM", "1000"))
    out_root = Path(os.environ.get("FC_OUT_ROOT", str(root / "runs/stage03f_B")))
    ref_root = Path(os.environ.get("FC_REF_ROOT", str(root / "runs/stage03f_A")))
    sc, tg, rule, drop = TASKS[task]
    tag = f"{sc}_{tg}/{rule}{'_noESLJu' if drop else ''}"
    print(f"== stage 03f-B == task={task} {tag} n_perm={n_perm} out={out_root} "
          f"start={time.strftime('%Y-%m-%dT%H:%M:%S%z')}", flush=True)
    sites = pd.read_csv(root / "data/daily/sites.csv").drop_duplicates("site_id").set_index("site_id")
    drivers = pd.read_parquet(root / "data/daily/daily.parquet", columns=["site_id"] + lc.DRIVER_COLS)
    cell, pp, T, spaces = load_cell(root, sc, tg, sites, drivers, lc, pr, ct, DROP_SITE if drop else None)
    print(f"CELL {cell} input={pp} md5={_md5(pp)} towers={T.K} drop={DROP_SITE if drop else 'none'}", flush=True)
    q0, _ = pr.rule_g0(T)
    D = spaces[rule.split("_")[0]]
    rng = np.random.default_rng([20261220, task])
    obs, perm, summ = permutation_test(pr, T, D, q0, n_perm, rng, tag=tag)
    # known answer: the identity permutation reproduces 03f-A (full tower set only)
    ka = None
    if not drop:
        ref = pd.read_csv(ref_root / cell / "rules.csv").set_index("rule").loc[rule]
        err = max(abs(obs["rho"] - ref["rho"]), abs(obs["contrast"] - ref["contrast"]))
        ka = {"ref_rho": float(ref["rho"]), "ref_contrast": float(ref["contrast"]), "max_abs_err": float(err),
              "ok": bool(err <= 1e-12)}
        print(f"KNOWN_ANSWER identity vs 03f-A: rho {obs['rho']:+.6f} vs {ref['rho']:+.6f}, contrast "
              f"{obs['contrast']:+.6f} vs {ref['contrast']:+.6f}, max|err| {err:.1e} -> {'PASS' if ka['ok'] else 'FAIL'}",
              flush=True)
    out = out_root / cell / (rule + ("_noESLJu" if drop else ""))
    out.mkdir(parents=True, exist_ok=True)
    perm.to_csv(out / "perm.csv", index=False)
    summ.update({"design": "03f-B", "task": task, "cell": cell, "rule": rule, "drop": DROP_SITE if drop else None,
                 "towers": int(T.K), "input": str(pp), "input_md5": _md5(pp), "known_answer": ka,
                 "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z")})
    with open(out / "summary.json", "w") as f:
        json.dump(summ, f, indent=1)
    print(f"RESULT {tag} obs rho={obs['rho']:+.4f} contrast={obs['contrast']:+.5f} fallback={obs['n_fallback']} | "
          f"perm rho {summ['perm_rho_mean']:+.4f} sd {summ['perm_rho_sd']:.4f}, contrast {summ['perm_con_mean']:+.5f} "
          f"sd {summ['perm_con_sd']:.5f} | p_rho={summ['p_rho']:.4f} p_con={summ['p_con']:.4f} "
          f"({summ['secs_per_draw']:.2f}s/draw)", flush=True)
    if ka is not None and not ka["ok"]:
        return 3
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
