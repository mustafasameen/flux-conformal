"""Stage 04b: TESSERA embeddings -> 16 PCA features per daily row, one daily table per scenario.
Per scenario: standardise the window-51 (tower, embedding year) vectors of the NON-test towers, fit PCA(16) on them
(each pair weighted once), transform every pair, append pc_00..pc_15 to each daily row by (tower, embedding year).
Fallback per pair: window 51 -> 101 -> 25; none -> PCs 0 (the training mean), counted. Writes
FC_EMB_OUT_ROOT/daily_emb_<scenario>/{daily.parquet, sites.csv, manifest.json}; the manifest's feature_columns gain the PCs.
Self-check: every original column of daily.parquet is unchanged, row for row, else exit 1."""
import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402

from fluxcp import models  # noqa: E402

N_PC = int(os.environ.get("FC_N_PC", "16"))
WINDOW_ORDER = (51, 101, 25)
ECOLS = [f"e{i:03d}" for i in range(128)]


def _md5(p):
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


def pick_vectors(emb):
    """One 128-vector per (site_id, emb_year): first window in WINDOW_ORDER with n_valid > 0 and finite values."""
    emb = emb[(emb["n_valid"] > 0) & np.isfinite(emb[ECOLS]).all(axis=1)]
    out, used = [], {}
    for (s, y), g in emb.groupby(["site_id", "emb_year"]):
        for w in WINDOW_ORDER:
            r = g[g["window_px"] == w]
            if len(r):
                out.append({"site_id": s, "emb_year": int(y), "window_used": w, **r.iloc[0][ECOLS].to_dict()})
                used[w] = used.get(w, 0) + 1
                break
    return pd.DataFrame(out), used


def build(daily, sites, vecs, scenario, years):
    split_col, _ = models.SCENARIO_COLS[scenario]
    test_sites = set(sites.loc[sites[split_col] == "test", "site_id"])
    d_year = pd.to_datetime(daily["date"]).dt.year.clip(min(years), max(years)).astype(int)
    pairs = pd.DataFrame({"site_id": daily["site_id"], "emb_year": d_year}).drop_duplicates().reset_index(drop=True)
    pv = pairs.merge(vecs, on=["site_id", "emb_year"], how="left")
    have = pv[ECOLS].notna().all(axis=1).to_numpy()
    train = have & ~pv["site_id"].isin(test_sites).to_numpy()
    X = pv[ECOLS].to_numpy(float)
    mu, sd = X[train].mean(axis=0), X[train].std(axis=0)
    sd = np.where(sd > 1e-8, sd, 1.0)
    Z = (X - mu) / sd
    pca = PCA(n_components=N_PC, random_state=0).fit(Z[train])
    P = np.zeros((len(pv), N_PC))
    P[have] = pca.transform(Z[have])
    pcols = [f"pc_{i:02d}" for i in range(N_PC)]
    pcs = pd.concat([pv[["site_id", "emb_year"]], pd.DataFrame(P, columns=pcols)], axis=1)
    info = {"scenario": scenario, "n_pairs": int(len(pv)), "n_pairs_missing": int((~have).sum()),
            "missing_pairs": pv.loc[~have, ["site_id", "emb_year"]].astype(str).agg("|".join, axis=1).tolist(),
            "n_pairs_train": int(train.sum()), "n_train_towers": int(pv.loc[train, "site_id"].nunique()),
            "n_test_towers": len(test_sites), "explained_variance_ratio": [round(float(v), 5) for v in pca.explained_variance_ratio_],
            "explained_variance_total": round(float(pca.explained_variance_ratio_.sum()), 5)}
    keyed = pd.DataFrame({"site_id": daily["site_id"].to_numpy(), "emb_year": d_year.to_numpy()})
    feats = keyed.merge(pcs, on=["site_id", "emb_year"], how="left")
    assert len(feats) == len(daily) and feats[pcols].notna().all().all()
    out = daily.copy()
    for c in pcols:
        out[c] = feats[c].to_numpy(np.float32)
    return out, pcols, info


def main():
    root = Path(os.environ.get("FC_ROOT", "."))
    daily_dir = Path(os.environ.get("FC_DAILY", str(root / "data/daily")))
    emb_dir = Path(os.environ.get("FC_EMB_DIR", str(root / "runs/stage04_tessera")))
    out_root = Path(os.environ.get("FC_EMB_OUT_ROOT", str(root / "data")))
    emb_man = json.loads((emb_dir / "manifest.json").read_text())
    if emb_man.get("fake") and os.environ.get("FC_ALLOW_DRY", "0") != "1":
        sys.exit(f"REFUSE: {emb_dir} is a stub fetch (fake=True); set FC_ALLOW_DRY=1")
    years = emb_man["years"]
    daily = pd.read_parquet(daily_dir / "daily.parquet")
    sites = pd.read_csv(daily_dir / "sites.csv")
    man_in = json.loads((daily_dir / "manifest.json").read_text())
    emb = pd.read_parquet(emb_dir / "embeddings.parquet")
    vecs, used = pick_vectors(emb)
    print(f"== stage 04b == daily={daily_dir} rows={len(daily)} emb={emb_dir} pairs_with_vector={len(vecs)} windows_used={used} "
          f"years={years} n_pc={N_PC} fake={emb_man.get('fake')}", flush=True)
    for scenario in ("spatial", "TA40"):
        out, pcols, info = build(daily, sites, vecs, scenario, years)
        orig = list(daily.columns)
        assert out[orig].equals(daily), "original columns changed"
        d = out_root / f"daily_emb_{scenario}"
        d.mkdir(parents=True, exist_ok=True)
        out.to_parquet(d / "daily.parquet", index=False)
        sites.to_csv(d / "sites.csv", index=False)
        man = dict(man_in)
        man["feature_columns"] = list(man_in["feature_columns"]) + pcols
        man["stage04b"] = {**info, "windows_used": {str(k): v for k, v in used.items()}, "emb_dir": str(emb_dir),
                           "embeddings_md5": _md5(emb_dir / "embeddings.parquet"), "source_daily_md5": _md5(daily_dir / "daily.parquet"),
                           "tessera_store": emb_man.get("store"), "geotessera": emb_man.get("geotessera"),
                           "finished_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}
        (d / "manifest.json").write_text(json.dumps(man, indent=1))
        print(f"WROTE {d} features={len(man['feature_columns'])} explained_variance_total={info['explained_variance_total']} "
              f"pairs={info['n_pairs']} missing={info['n_pairs_missing']} {info['missing_pairs'][:10]} "
              f"train_towers={info['n_train_towers']} test_towers={info['n_test_towers']}", flush=True)
        print(f"SELF_CHECK {scenario}: original {len(orig)} columns identical row for row -> PASS", flush=True)


if __name__ == "__main__":
    main()
