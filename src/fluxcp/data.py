"""Stage 01 logic: hourly flux-tower CSVs -> daily tables, splits, folds."""
import ast
import hashlib
import os
from pathlib import Path

import numpy as np
import pandas as pd

TARGETS = ["GPP", "ET", "NEE"]
MIN_MEASURED_HOURS = 12
SCENARIOS = {"spatial": "spatial-easy40", "TA40": "TA40"}
N_FOLDS = 10
PFT_PREFIX = "PFT_"


# ---------------------------------------------------------------- benchmark constants
def _literal_assign(tree, name):
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name) and t.id == name:
                    return ast.literal_eval(node.value)
    raise KeyError(f"{name} not found")


def parse_benchmark_constants(bench_repo):
    """Read split groups and non-feature columns from dataloader.py without importing it."""
    src = (Path(bench_repo) / "dataloader.py").read_text()
    tree = ast.parse(src)
    test = _literal_assign(tree, "_SPATIAL_TEST_GROUPS")
    val = _literal_assign(tree, "_SPATIAL_VAL_GROUPS")
    nonfeat = _literal_assign(tree, "_NON_FEATURE_COLS")
    return test, val, list(nonfeat)


def benchmark_commit(bench_repo):
    """Commit sha from .git/HEAD (and the ref file it points to); no git command."""
    gitdir = Path(bench_repo) / ".git"
    try:
        head = (gitdir / "HEAD").read_text().strip()
        if head.startswith("ref:"):
            ref = head.split(None, 1)[1]
            p = gitdir / ref
            if p.exists():
                return p.read_text().strip()
            for line in (gitdir / "packed-refs").read_text().splitlines():
                if line.endswith(" " + ref):
                    return line.split()[0]
            return "unknown"
        return head
    except OSError:
        return "unknown"


def code_version():
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


# ---------------------------------------------------------------- daily rule
def aggregate_targets(hourly, targets=TARGETS, min_hours=MIN_MEASURED_HOURS):
    """Group an hourly frame (needs 'date', 'qc_mask', targets) into daily targets.

    Rule, as in the benchmark (utils/aggregation.py, count-based threshold, no
    early masking): the day's value is the mean of ALL non-NaN hourly values,
    gap-filled hours included; the day is valid only if at least `min_hours`
    hours have qc_mask True (and the mean is defined). Invalid days get NaN.

    Returns a frame indexed by date with columns n_measured_hours, <T>, valid_<T>.
    """
    g = hourly.groupby("date")
    out = pd.DataFrame({"n_measured_hours": g["qc_mask"].sum().astype(int)})
    for t in targets:
        mean_all = g[t].mean()  # mean over all hours; NaN hours skipped
        ok = (out["n_measured_hours"] >= min_hours) & mean_all.notna()
        out[t] = mean_all.where(ok)
        out["valid_" + t] = ok
    return out


# ---------------------------------------------------------------- one-hots
def pft_columns(columns):
    return [c for c in columns if c.startswith(PFT_PREFIX)]


def igbp_from_onehots(onehots, strict=True):
    """IGBP code from a per-hour (or per-site) one-hot frame of PFT_* columns.

    Constant over time is asserted when strict. Exactly one True one-hot is
    asserted when strict. Non-strict: returns (igbp, problem_text_or_None) using
    the most frequent True column.
    """
    oh = onehots.astype(bool)
    cols = list(oh.columns)
    problem = None
    constant = bool((oh.nunique(dropna=False) <= 1).all())
    n_true_cols = int(oh.any(axis=0).sum())
    ever = oh.sum(axis=0)
    if strict:
        assert constant, "PFT one-hots are not constant over time"
        assert n_true_cols == 1, f"expected exactly one True PFT, got {n_true_cols}"
    else:
        if not constant:
            problem = "pft_not_constant"
        if n_true_cols != 1:
            problem = (problem + ";" if problem else "") + f"n_true_pft={n_true_cols}"
    if ever.max() == 0:
        return None, problem
    best = ever.idxmax()
    return best[len(PFT_PREFIX):], problem


# ---------------------------------------------------------------- per-site processing
def _as_bool(s):
    if s.dtype == bool:
        return s
    return s.astype(str).str.strip().str.lower().isin(["true", "1", "1.0"])


def process_site(path, non_feature_cols):
    """Read one hourly CSV and return (daily_df, info_dict)."""
    path = Path(path)
    site = path.stem
    raw = pd.read_csv(path, low_memory=False)
    n_rows_in = len(raw)
    info = {"site_id": site, "rows_in": n_rows_in}

    raw["time"] = pd.to_datetime(raw["time"], format="%Y-%m-%d %H:%M:%S", errors="coerce")
    bad_time = int(raw["time"].isna().sum())
    raw = raw[raw["time"].notna()]
    n_dup = int(raw["time"].duplicated().sum())
    raw = raw[~raw["time"].duplicated(keep="first")].copy()
    info["hours_dropped_bad_time"] = bad_time
    info["hours_dropped_duplicate_time"] = n_dup
    info["rows_after_hour_filters"] = len(raw)

    pft = pft_columns(raw.columns)
    for c in pft + ["qc_mask"]:
        raw[c] = _as_bool(raw[c])
    igbp, problem = igbp_from_onehots(raw[pft], strict=False)
    info["igbp"] = igbp
    info["pft_problem"] = problem
    info["tower_lat"] = float(pd.to_numeric(raw["tower_lat"], errors="coerce").median())
    info["tower_lon"] = float(pd.to_numeric(raw["tower_lon"], errors="coerce").median())

    raw["date"] = raw["time"].dt.floor("D")
    feature_cols = [c for c in raw.columns
                    if c not in non_feature_cols and not c.startswith(PFT_PREFIX) and c != "date"]
    for c in feature_cols + TARGETS:
        raw[c] = pd.to_numeric(raw[c], errors="coerce")

    daily = aggregate_targets(raw)
    feats = raw.groupby("date")[feature_cols].mean()
    daily = daily.join(feats)
    for c in pft:  # constant per site, set from igbp so every row is a clean one-hot
        daily[c] = int(igbp is not None and c == PFT_PREFIX + igbp)
    daily = daily.reset_index()
    daily.insert(0, "site_id", site)
    daily["year"] = daily["date"].dt.year
    daily["month"] = daily["date"].dt.month
    daily["doy"] = daily["date"].dt.dayofyear
    daily["igbp"] = igbp

    info["n_days"] = len(daily)
    for t in TARGETS:
        info["n_days_valid_" + t] = int(daily["valid_" + t].sum())
    info["days_dropped_no_valid_target"] = 0  # no day is dropped; flags carry validity
    info["rows_out"] = len(daily)
    return daily, info


def order_columns(df, feature_cols):
    head = ["site_id", "date", "year", "month", "doy"]
    tgt = []
    for t in TARGETS:
        tgt += [t, "valid_" + t]
    pft = sorted(pft_columns(df.columns))
    cols = head + tgt + ["n_measured_hours"] + sorted(feature_cols) + pft + ["igbp"]
    return df[cols]


# ---------------------------------------------------------------- splits and folds
def assign_split(site_ids, test_list, val_list):
    test, val = set(test_list), set(val_list)
    return {s: ("test" if s in test else "val" if s in val else "train") for s in site_ids}


def assign_folds(site_ids, split, seed=0, n_folds=N_FOLDS):
    """Fold id per site: non-test sites shuffled (sorted first, seed) round-robin; test = -1."""
    non_test = sorted(s for s in site_ids if split[s] != "test")
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(non_test))
    fold = {s: -1 for s in site_ids}
    for rank, idx in enumerate(order):
        fold[non_test[idx]] = rank % n_folds
    return fold


def build_sites_table(site_info, test_groups, val_groups):
    ids = sorted(site_info)
    df = pd.DataFrame({
        "site_id": ids,
        "igbp": [site_info[s]["igbp"] for s in ids],
        "tower_lat": [site_info[s]["tower_lat"] for s in ids],
        "tower_lon": [site_info[s]["tower_lon"] for s in ids],
        "n_days": [site_info[s]["n_days"] for s in ids],
        "n_days_valid_GPP": [site_info[s]["n_days_valid_GPP"] for s in ids],
        "n_days_valid_ET": [site_info[s]["n_days_valid_ET"] for s in ids],
    })
    for short, key in SCENARIOS.items():
        split = assign_split(ids, test_groups[key], val_groups[key])
        fold = assign_folds(ids, split, seed=0)
        df["split_" + short] = [split[s] for s in ids]
        df["fold_" + short] = [fold[s] for s in ids]
    return df
