"""Stage 04e reader: base vs TESSERA-embedding models, paired by test tower.
Inputs: FC_BASE_02 / FC_EMB_02 (stage-02 roots, preds.parquet: per-site RMSE of the XGBoost mean on the full-fit test
rows) and FC_BASE_03B / FC_EMB_03B (stage-03b roots, per_site.csv: coverage, width, interval score per arm).
Prints T1-T3 mechanically, then descriptive paired contrasts for every arm present in both. Site bootstrap 4000, seed 0;
50-km geographic-cluster bootstrap beside it."""
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from fluxcp import controls as ct  # noqa: E402
from fluxcp import evaluate as ev  # noqa: E402
from fluxcp import metrics as mt  # noqa: E402

DELTA = ["US-Sne", "US-Snf", "US-Tw1", "US-Tw3", "US-Tw4"]
ARMS = ["A1", "A4", "A9", "A7", "S9", "C9", "A8", "A8q", "A8g", "A8qg"]
NB, SEED, TOL = int(os.environ.get("FC_N_BOOT", "4000")), 0, 1e-12


def cell_name(c):
    return f"{c[0]}_{c[1]}"


def site_rmse(preds_path):
    p = pd.read_parquet(preds_path, columns=["site_id", "y", "role", "fit", "xgb_mean"])
    p = p[(p["role"] == "test") & (p["fit"] == "full")]
    g = p.assign(se=(p["xgb_mean"] - p["y"]) ** 2).groupby("site_id")
    return pd.DataFrame({"site_id": g.size().index, "n_days": g.size().to_numpy(), "rmse": np.sqrt(g["se"].mean()).to_numpy()})


def paired(a, b, col, cmap):
    d, lo, hi = mt.paired_site_bootstrap(a, b, col, n_boot=NB, seed=SEED)
    _, glo, ghi = ct.cluster_bootstrap_paired(a, b, col, cmap, n_boot=NB, seed=SEED)
    return d, lo, hi, glo, ghi


def fmt(t):
    return f"{t[0]:+.4g} site CI [{t[1]:+.4g},{t[2]:+.4g}] 50-km [{t[3]:+.4g},{t[4]:+.4g}]"


def main():
    root = Path(os.environ.get("FC_ROOT", "."))
    b02 = Path(os.environ.get("FC_BASE_02", str(root / "runs/stage02")))
    e02 = Path(os.environ.get("FC_EMB_02", str(root / "runs/stage02_emb")))
    b3b = Path(os.environ.get("FC_BASE_03B", str(root / "runs/stage03b")))
    e3b = Path(os.environ.get("FC_EMB_03B", str(root / "runs/stage03b_emb")))
    sites = pd.read_csv(Path(os.environ.get("FC_DAILY", str(root / "data/daily"))) / "sites.csv")
    print(f"== stage 04e compare == base02={b02} emb02={e02} base03b={b3b} emb03b={e3b} n_boot={NB}")
    for d in (e02, e3b):
        for c in ev.CELLS:
            m = d / cell_name(c) / "manifest.json"
            if m.exists():
                man = json.loads(m.read_text())
                if (man.get("dry") or man.get("fake_quantile_models")) and os.environ.get("FC_ALLOW_DRY", "0") != "1":
                    sys.exit(f"REFUSE dry input {m}")
    res = {}
    for c in ev.CELLS:
        cn = cell_name(c)
        rb, re_ = site_rmse(b02 / cn / "preds.parquet"), site_rmse(e02 / cn / "preds.parquet")
        cmap = ct.geo_clusters(sites, sorted(rb["site_id"]), 50.0)
        res[c] = {"rmse": paired(rb, re_, "rmse", cmap), "rmse_base": float(rb["rmse"].mean()), "rmse_emb": float(re_["rmse"].mean())}
        pb, pe = pd.read_csv(b3b / cn / "per_site.csv"), pd.read_csv(e3b / cn / "per_site.csv")
        for arm in ARMS:
            a, b = pb[pb["arm"] == arm], pe[pe["arm"] == arm]
            if not len(a) or not len(b):
                continue
            res[c][arm] = {col: paired(a, b, col, cmap) for col in ("coverage", "mean_width", "interval_score")}
            res[c][arm]["cov_base"], res[c][arm]["cov_emb"] = float(a["coverage"].mean()), float(b["coverage"].mean())
            res[c][arm]["delta_base"] = float(a[a["site_id"].isin(DELTA)]["coverage"].mean()) if c == ("spatial", "GPP") else np.nan
            res[c][arm]["delta_emb"] = float(b[b["site_id"].isin(DELTA)]["coverage"].mean()) if c == ("spatial", "GPP") else np.nan
        print(f"{cn}: mean per-site RMSE base {res[c]['rmse_base']:.4g} emb {res[c]['rmse_emb']:.4g}; emb - base {fmt(res[c]['rmse'])}")
    sp = ("spatial", "GPP")
    t1 = res[sp]["rmse"][2] < 0
    print(f"\nT1 {'PASS' if t1 else 'FAIL'} -- spatial GPP per-site RMSE emb - base CI below 0: {fmt(res[sp]['rmse'])}")
    is9 = res[sp]["A9"]["interval_score"]
    cov_ok = all(abs(res[c]["A9"]["coverage"][0]) < 0.03 for c in ev.CELLS)
    t2 = is9[2] < 0 and cov_ok
    print(f"T2 {'PASS' if t2 else 'FAIL'} -- spatial GPP A9 interval score emb - base CI below 0: {fmt(is9)}; "
          f"|coverage change| < 0.03 in all cells: {cov_ok} (" +
          " ".join(f"{cell_name(c)} {res[c]['A9']['coverage'][0]:+.4f}" for c in ev.CELLS) + ")")
    db, de = res[sp]["A9"]["delta_base"], res[sp]["A9"]["delta_emb"]
    t3 = de - db >= 0.05 - TOL
    print(f"T3 {'PASS' if t3 else 'FAIL'} -- spatial GPP Delta-5 A9 coverage base {db:.3f} emb {de:.3f} (gain {de - db:+.3f}, need >= +0.05)")
    print("\nDESCRIPTIVE paired contrasts, emb - base:")
    for c in ev.CELLS:
        for arm in ARMS:
            if arm not in res[c]:
                continue
            r = res[c][arm]
            extra = f" Delta-5 {r['delta_base']:.3f}->{r['delta_emb']:.3f}" if c == sp else ""
            print(f"  {cell_name(c):<12}{arm:<5} cov {r['cov_base']:.3f}->{r['cov_emb']:.3f} ({fmt(r['coverage'])}) | "
                  f"width {fmt(r['mean_width'])} | IS {fmt(r['interval_score'])}{extra}")


if __name__ == "__main__":
    main()
