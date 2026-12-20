"""Stage 05b library: CarbonBench rows with flux, features, fit plan, QRF fits, K6 check.

Rows: the official loader's filter (carbonbench._targets_official_frame, replicated here only to KEEP the three flux columns),
joined to the 18 predictors, complete-predictor days only. Features: the 18 predictors + one-hot IGBP over the fixed official
list; no coordinates, no Koppen. QRF: models.make_models' QRF branch (same constructor arguments, same quantile call).
"""
from __future__ import annotations

import hashlib
import json
import resource
import sys
from importlib import metadata
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from . import carbonbench as cb
from . import models

OFFICIAL_IGBP = ["CRO", "CSH", "CVM", "DBF", "DNF", "EBF", "ENF", "GRA", "MF", "OSH", "SAV", "SNO", "URB", "WAT", "WET", "WSA"]
IGBP_COLS = [f"IGBP_{c}" for c in OFFICIAL_IGBP]
TARGETS = {"GPP": "GPP_NT_VUT_USTAR50", "RECO": "RECO_NT_VUT_USTAR50", "NEE": "NEE_VUT_USTAR50"}
TASK_TARGETS = ("GPP", "RECO", "NEE")
FIT_IDS = [str(i) for i in range(10)] + ["full"]
TRAIN_QC_MIN = 0.5
PRED_QC = 1.0
ROW_COLS = ["date", "site", "IGBP", "month", "QC", *cb.PREDICTORS, *TARGETS.values()]
PRED_OUT_COLS = ["site", "date", "role", "fit", "QC", "IGBP", "month", "y", "qrf_q05", "qrf_q50", "qrf_q95", "clim"]
# registered md5 prefixes (enforced by the stages except in DRY mode)
REGISTERED_K6 = {"calibration_list_md5": "334a2f18", "test_list_md5": "67f609ef", "folds_md5": "a32fb852",
                 "vectors_md5": "a60c879e", "k": 22}


class K6Mismatch(RuntimeError):
    """A K6 pre-commitment value differs from the audit manifest (or from the registered value)."""


# ------------------------------------------------------------------ task map
def task_map(task_id):
    """Array task 0..32 -> (target, fit); GPP first (tasks 0-10), then RECO, then NEE; fits 0..9 then full."""
    t = int(task_id)
    if not 0 <= t <= 32:
        raise ValueError(f"task id {t} outside 0..32")
    return TASK_TARGETS[t // 11], FIT_IDS[t % 11]


# ------------------------------------------------------------------ rows
def targets_with_flux(df, koppen, koppen_short):
    """The official filter of carbonbench._targets_official_frame (-9999 -> NaN, dates >= 2000-02-24, rounded coordinates,
    Koppen mapped, dropna over date, site, lat, lon, IGBP, Koppen, Koppen_short, the three fluxes and QC), but the three flux
    columns are KEPT. Returns date, site, IGBP, QC, GPP..., RECO..., NEE... in the official row order."""
    df = df.replace(-9999, np.nan)
    df["TIMESTAMP"] = cb._to_date(df["TIMESTAMP"])
    df = df.rename(columns={"TIMESTAMP": "date"})
    df = df[df["date"] >= pd.to_datetime(cb.DATE_CUTOFF)].copy()
    df["lat"], df["lon"] = np.round(df["lat"].to_numpy(float), 3), np.round(df["lon"].to_numpy(float), 3)
    df["Koppen"] = df["site"].map(koppen)
    df["Koppen_short"] = df["site"].map(koppen_short)
    official = ["date", "site", "lat", "lon", "IGBP", "Koppen", "Koppen_short", *cb.CB_FLUX_COLS, cb.QC_COL]
    df = df[df[official].notna().all(axis=1)]
    df = df[["date", "site", "IGBP", cb.QC_COL, *cb.CB_FLUX_COLS]].rename(columns={cb.QC_COL: "QC"})
    return df.reset_index(drop=True)


def rows_from_frames(targets, modis, era):
    """targets (with flux) + features -> rows. Uses carbonbench.join_complete (left joins on (date, site)); keeps complete days."""
    t = targets.rename(columns={"QC": cb.QC_COL})
    j, cnt = cb.join_complete(t, modis, era)
    rows = j[j["complete"]].rename(columns={cb.QC_COL: "QC"}).copy()
    rows["month"] = rows["date"].dt.month.astype(int)
    rows = rows[ROW_COLS].reset_index(drop=True)
    return rows, {"n_targets_after_load": int(len(targets)), **cnt}


def load_rows(cb_dir):
    """Read the CarbonBench files in cb_dir and return (rows, counts). No sorting: the row order is the official one, which
    tower_vectors needs to reproduce the audit's vectors exactly."""
    cb_dir = Path(cb_dir)
    koppen = json.load(open(cb_dir / "koppen_sites.json"))
    koppen_short = json.load(open(cb_dir / "koppen_sites_short.json"))
    tpath = cb_dir / "target_fluxes_v2.parquet"
    need = ["TIMESTAMP", "site", "lat", "lon", "IGBP", *cb.CB_FLUX_COLS, cb.QC_COL]
    miss = [c for c in need if c not in pq.read_schema(tpath).names]
    if miss:
        raise cb.CheckFailed(f"targets file lacks {miss}")
    targets = targets_with_flux(pd.read_parquet(tpath, columns=need), koppen, koppen_short)
    modis, era = cb.load_features_official(cb_dir / "MOD09GA.parquet", cb_dir / "era5_minimal.parquet")
    return rows_from_frames(targets, modis, era)


# ------------------------------------------------------------------ features
def feature_names():
    return list(cb.PREDICTORS) + IGBP_COLS


def feature_matrix(rows):
    """(n x 34 float32 matrix, names, n rows with an IGBP outside the official list). Unknown IGBP -> all-zero one-hot."""
    X = rows[list(cb.PREDICTORS)].to_numpy(np.float32)
    codes = pd.Categorical(rows["IGBP"].to_numpy(), categories=OFFICIAL_IGBP).codes
    oh = np.zeros((len(rows), len(OFFICIAL_IGBP)), np.float32)
    known = codes >= 0
    oh[np.nonzero(known)[0], codes[known]] = 1.0
    return np.hstack([X, oh]), feature_names(), int((~known).sum())


# ------------------------------------------------------------------ fit plan
def build_plan(sites, folds):
    """sites: audit sites.csv (site, role); folds: audit folds.csv (site, fold). Fit f in 0..9: train = calibration towers with
    fold != f, predict = calibration towers with fold == f (role "calib"). Fit "full": train = all calibration towers, predict =
    all candidates (audit role "test" or "excluded"), role = the audit role."""
    cal = sorted(sites.loc[sites["role"] == "calibration", "site"])
    if set(folds["site"]) != set(cal):
        raise ValueError("folds.csv towers differ from the calibration towers of sites.csv")
    fold_of = dict(zip(folds["site"], folds["fold"].astype(int)))
    cand = sites[sites["role"].isin(["test", "excluded"])]
    plan = []
    for f in range(10):
        pr = [s for s in cal if fold_of[s] == f]
        tr = [s for s in cal if fold_of[s] != f]
        if not pr:
            raise ValueError(f"fold {f} has no calibration tower")
        plan.append({"fit": str(f), "train_sites": tr, "pred_sites": pr, "pred_role": {s: "calib" for s in pr}})
    plan.append({"fit": "full", "train_sites": cal, "pred_sites": sorted(cand["site"]),
                 "pred_role": dict(zip(cand["site"], cand["role"]))})
    check_plan(plan, sites)
    return plan


def check_plan(plan, sites):
    """Leakage asserts on the plan: no predicted tower in its fit's training set; only calibration towers train."""
    role = dict(zip(sites["site"], sites["role"]))
    for p in plan:
        tr, pr = set(p["train_sites"]), set(p["pred_sites"])
        assert tr, f"fit {p['fit']}: empty training set"
        assert not (tr & pr), f"fit {p['fit']}: predicted towers in training: {sorted(tr & pr)[:5]}"
        bad = sorted(s for s in tr if role.get(s) != "calibration")
        assert not bad, f"fit {p['fit']}: non-calibration (test/excluded/other) towers in training: {bad[:5]}"
    assert len({p["fit"] for p in plan}) == len(plan)


# ------------------------------------------------------------------ QRF
def make_qrf(cfg, n_jobs, n_estimators=None):
    """models.make_models' QRF branch: RandomForestQuantileRegressor(n_jobs=n_jobs, **cfg["qrf"]), or the TEST-ONLY stand-in
    when FC_FAKE_QUANTILE_MODELS=1 (test only)."""
    q = dict(cfg["qrf"])
    if n_estimators is not None:
        q["n_estimators"] = int(n_estimators)
    if models.fake_quantile_models_on():
        return models._FakeQRF(n_jobs=n_jobs, n_estimators=q["n_estimators"], random_state=0)
    from quantile_forest import RandomForestQuantileRegressor
    return RandomForestQuantileRegressor(n_jobs=n_jobs, **q)


def qrf_predict(model, cfg, X):
    qs = cfg["quantiles"]["qrf"]
    qp = np.asarray(model.predict(X, quantiles=qs))
    return {f"qrf_q{int(round(q * 100)):02d}": qp[:, j] for j, q in enumerate(qs)}


def fit_config(cfg, target, fit, n_trees):
    q = dict(cfg["qrf"])
    q["n_estimators"] = int(n_trees)
    return {"target": target, "fit": str(fit), "qrf": q, "quantiles": list(cfg["quantiles"]["qrf"]),
            "train_qc_min": TRAIN_QC_MIN, "pred_qc": PRED_QC, "features": feature_names(),
            "fake_quantile_models": bool(models.fake_quantile_models_on())}


def fit_one(rows, X_all, item, target, cfg, n_trees, n_jobs):
    """One fit of the plan on `rows` (feature matrix X_all aligned to rows). Returns (preds frame PRED_OUT_COLS, meta)."""
    col = TARGETS[target]
    site = rows["site"].to_numpy()
    qc = rows["QC"].to_numpy(float)
    m_tr = np.isin(site, item["train_sites"]) & (qc >= TRAIN_QC_MIN)
    m_pr = np.isin(site, item["pred_sites"]) & (qc == PRED_QC)
    tr_sites, pr_sites = set(site[m_tr]), set(site[m_pr])
    assert not (tr_sites & pr_sites), f"fit {item['fit']}: a predicted tower is in the training rows"
    assert tr_sites <= set(item["train_sites"]) and pr_sites <= set(item["pred_sites"])
    missing = sorted(set(item["pred_sites"]) - pr_sites)
    assert not missing, f"fit {item['fit']}: predicted towers without QC = 1 rows: {missing[:5]}"
    y_all = rows[col].to_numpy(float)
    assert np.isfinite(y_all[m_tr]).all() and np.isfinite(y_all[m_pr]).all(), "non-finite target in used rows"
    model = make_qrf(cfg, n_jobs, n_trees)
    model.fit(X_all[m_tr], y_all[m_tr])
    pred = qrf_predict(model, cfg, X_all[m_pr])
    tr = pd.DataFrame({"igbp": rows["IGBP"].to_numpy()[m_tr], "month": rows["month"].to_numpy()[m_tr], "y": y_all[m_tr]})
    pr = pd.DataFrame({"igbp": rows["IGBP"].to_numpy()[m_pr], "month": rows["month"].to_numpy()[m_pr], "y": y_all[m_pr]})
    clim = models.climatology_predict(tr, pr, "y").to_numpy()
    out = pd.DataFrame({"site": site[m_pr], "date": rows["date"].to_numpy()[m_pr],
                        "role": [item["pred_role"][s] for s in site[m_pr]], "fit": str(item["fit"]), "QC": qc[m_pr],
                        "IGBP": rows["IGBP"].to_numpy()[m_pr], "month": rows["month"].to_numpy()[m_pr], "y": y_all[m_pr],
                        **pred, "clim": clim})[PRED_OUT_COLS]
    meta = {"n_train_rows": int(m_tr.sum()), "n_train_sites": len(tr_sites), "n_pred_rows": int(m_pr.sum()),
            "n_pred_sites": len(pr_sites)}
    return out, meta


# ------------------------------------------------------------------ K6
def md5_ids(ids):
    return hashlib.md5(("\n".join(sorted(ids)) + "\n").encode()).hexdigest()


def k6_check(audit_dir, registered=False):
    """Recompute the K6 values from the audit directory and compare with the audit manifest's K6 block (and, with
    registered=True, with the md5 prefixes and k). Raises K6Mismatch; returns the recomputed values."""
    a = Path(audit_dir)
    k6 = json.load(open(a / "manifest.json"))["K6"]
    sites = pd.read_csv(a / "sites.csv")
    cal = sites.loc[sites["role"] == "calibration", "site"].tolist()
    tst = sites.loc[sites["role"] == "test", "site"].tolist()
    k = cb.k_rule(len(cal))
    got = {"calibration_list_md5": md5_ids(cal), "test_list_md5": md5_ids(tst), "folds_md5": cb.file_md5(a / "folds.csv"),
           "vectors_md5": cb.file_md5(a / "vectors.csv"), "k": k, "k_md5": hashlib.md5(str(k).encode()).hexdigest(),
           "K_cal": len(cal), "n_test": len(tst)}
    bad = {key: {"recomputed": v, "manifest": k6.get(key)} for key, v in got.items() if v != k6.get(key)}
    if registered:
        for key, want in REGISTERED_K6.items():
            if not str(got[key]).startswith(str(want)):
                bad[f"registered_{key}"] = {"recomputed": got[key], "registered": want}
    if bad:
        raise K6Mismatch(f"K6 mismatch: {json.dumps(bad)}")
    return got


# ------------------------------------------------------------------ small helpers shared by the stages
def code_md5(*paths):
    return {Path(p).name: cb.file_md5(p) for p in paths}


def versions():
    out = {}
    for pkg in ("numpy", "pandas", "scikit-learn", "quantile-forest", "pyarrow", "scipy", "joblib"):
        try:
            out[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            out[pkg] = "absent"
    out["python"] = sys.version.split()[0]
    return out


def peak_rss_mb():
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return float(r) / (1 << 20) if sys.platform == "darwin" else float(r) / 1024.0
