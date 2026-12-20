"""Stage 02 logic: feature selection, fold plan, model factory, fit/predict for one fit.

Fixed settings only: no early stopping, no eval_set, no tuning.
"""
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

PFT_PREFIX = "PFT_"
PRED_COLS = ["xgb_mean", "lgb_q05", "lgb_q95", "qrf_q05", "qrf_q50", "qrf_q95"]
FORBIDDEN_EXACT = {"GPP", "ET", "NEE", "n_measured_hours", "site_id", "date", "year", "month", "doy", "igbp",
                   "tower_lat", "tower_lon", "qc_mask", "time"}
SCENARIO_COLS = {"spatial": ("split_spatial", "fold_spatial"), "TA40": ("split_TA40", "fold_TA40")}


def code_sha256():
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


# ---------------------------------------------------------------- config
def load_config(path, dry=False):
    """Read the config (YAML; the shipped file is JSON-compatible so PyYAML is optional) and apply `dry`."""
    text = Path(path).read_text()
    try:
        import yaml
        cfg = yaml.safe_load(text)
    except ImportError:
        cfg = json.loads(text)
    dry_block = cfg.pop("dry")
    if dry:
        for k in ("xgb", "lgb", "qrf"):
            cfg[k]["n_estimators"] = dry_block["n_estimators"]
        cfg["folds"] = list(dry_block["folds"])
    else:
        cfg["folds"] = list(range(10))
    return cfg


def config_sha256(cfg):
    return hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()


# ---------------------------------------------------------------- features
def is_forbidden(name):
    return name in FORBIDDEN_EXACT or name.startswith("valid_")


def check_features(features):
    bad = [f for f in features if is_forbidden(f)]
    if bad:
        raise ValueError(f"forbidden columns in feature list: {bad}")
    return list(features)


def select_features(manifest_feature_columns, daily_columns):
    pft = sorted(c for c in daily_columns if c.startswith(PFT_PREFIX))
    feats = list(manifest_feature_columns) + pft
    check_features(feats)
    missing = [f for f in feats if f not in set(daily_columns)]
    if missing:
        raise ValueError(f"feature columns missing from daily table: {missing}")
    return feats


# ---------------------------------------------------------------- fold plan
def fold_plan(sites, scenario, folds=tuple(range(10))):
    """List of fits: dict(fit, train_sites, calib_sites, test_sites). Test sites never train.

    fit k: train = non-test sites with fold != k, calib = non-test sites with fold == k.
    fit "full": train = all non-test sites, calib = none.
    """
    split_col, fold_col = SCENARIO_COLS[scenario]
    test = sorted(sites.loc[sites[split_col] == "test", "site_id"])
    nontest = sites[sites[split_col] != "test"]
    plan = []
    for k in folds:
        calib = sorted(nontest.loc[nontest[fold_col] == k, "site_id"])
        train = sorted(nontest.loc[nontest[fold_col] != k, "site_id"])
        plan.append({"fit": str(k), "train_sites": train, "calib_sites": calib, "test_sites": test})
    plan.append({"fit": "full", "train_sites": sorted(nontest["site_id"]), "calib_sites": [], "test_sites": test})
    for p in plan:
        check_plan(p)
    return plan


def check_plan(p):
    tr, ca, te = set(p["train_sites"]), set(p["calib_sites"]), set(p["test_sites"])
    assert tr, f"fit {p['fit']}: empty training set"
    assert not (tr & ca), f"fit {p['fit']}: calib sites in training: {sorted(tr & ca)}"
    assert not (tr & te), f"fit {p['fit']}: test sites in training: {sorted(tr & te)}"
    assert not (ca & te), f"fit {p['fit']}: calib and test overlap"


# ---------------------------------------------------------------- models
class _FakeQRF:
    """TEST-ONLY stand-in for quantile_forest.RandomForestQuantileRegressor (per-tree prediction quantiles)."""

    def __init__(self, n_jobs=1, n_estimators=10, random_state=0, **_ignored):
        from sklearn.ensemble import RandomForestRegressor
        self.rf = RandomForestRegressor(n_estimators=n_estimators, min_samples_leaf=5, max_features=0.33,
                                        n_jobs=n_jobs, random_state=random_state)

    def fit(self, X, y):
        self.rf.fit(X, y)
        return self

    def predict(self, X, quantiles=(0.5,)):
        per_tree = np.stack([t.predict(X) for t in self.rf.estimators_], axis=1)
        return np.quantile(per_tree, list(quantiles), axis=1).T


def fake_quantile_models_on():
    return os.environ.get("FC_FAKE_QUANTILE_MODELS", "0") == "1"


def make_models(cfg, n_jobs):
    """Return dict(xgb=model, lgb={q: model}, qrf=model). Real libraries unless the TEST-ONLY switch is set."""
    import xgboost
    xgb = xgboost.XGBRegressor(objective="reg:squarederror", n_jobs=n_jobs, **cfg["xgb"])
    if fake_quantile_models_on():  # TEST ONLY: never set by the stage launcher
        from sklearn.ensemble import GradientBoostingRegressor
        lgb = {q: GradientBoostingRegressor(loss="quantile", alpha=q, n_estimators=cfg["lgb"]["n_estimators"],
                                            max_depth=3, random_state=0) for q in cfg["quantiles"]["lgb"]}
        qrf = _FakeQRF(n_jobs=n_jobs, n_estimators=cfg["qrf"]["n_estimators"], random_state=0)
    else:
        import lightgbm
        from quantile_forest import RandomForestQuantileRegressor
        lgb = {q: lightgbm.LGBMRegressor(objective="quantile", alpha=q, n_jobs=n_jobs, **cfg["lgb"])
               for q in cfg["quantiles"]["lgb"]}
        qrf = RandomForestQuantileRegressor(n_jobs=n_jobs, **cfg["qrf"])
    return {"xgb": xgb, "lgb": lgb, "qrf": qrf}


def fit_predict(models, cfg, X_train, y_train, X_pred):
    """Fit all models on the training rows; return a frame with PRED_COLS for X_pred."""
    models["xgb"].fit(X_train, y_train)
    for m in models["lgb"].values():
        m.fit(X_train, y_train)
    models["qrf"].fit(X_train, y_train)
    out = {"xgb_mean": models["xgb"].predict(X_pred)}
    for q, m in models["lgb"].items():
        out[f"lgb_q{int(round(q * 100)):02d}"] = m.predict(X_pred)
    qs = cfg["quantiles"]["qrf"]
    qp = np.asarray(models["qrf"].predict(X_pred, quantiles=qs))
    for j, q in enumerate(qs):
        out[f"qrf_q{int(round(q * 100)):02d}"] = qp[:, j]
    return pd.DataFrame(out)[PRED_COLS]


# ---------------------------------------------------------------- sanity helpers
def climatology_predict(train, calib, target):
    """IGBP x month mean of `target` over train rows, applied to calib rows; fallback = overall train mean."""
    g = train.groupby(["igbp", "month"])[target].mean()
    key = pd.MultiIndex.from_frame(calib[["igbp", "month"]])
    pred = pd.Series(g.reindex(key).to_numpy(), index=calib.index)
    return pred.fillna(train[target].mean())
