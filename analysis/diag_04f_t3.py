"""Stage 04f diagnostic of the 04e read. No refit; reads stored predictions and intervals.

(a) T3w: emb A9 against the base QRF bands widened uniformly to emb A9's site-weighted mean floored width (the 03e _wm
    control, lc.width_matched_floored, test predictions only). Delta-5 coverage gain is the registered prediction.
(b) T1c: out-of-site per-tower RMSE of xgb_mean on the cross-fitted calibration rows, emb - base, over the non-test towers.

Known answers first: A9 per-tower coverage and width reproduce stage 03 per_site.csv; test-tower RMSE reproduces 04e.
Writes FC_OUT_ROOT/<cell>/{per_site.csv, contrasts.csv}, FC_OUT_ROOT/read.txt and manifest.json.
FC_SELFTEST_ONLY=1 runs the synthetic self-test and exits (no data read)."""
from __future__ import annotations

import hashlib
import json
import os
import sys
import traceback
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from fluxcp import controls as ct  # noqa: E402
from fluxcp import locality as lc  # noqa: E402
from fluxcp import metrics as mt  # noqa: E402

TASKS = [("spatial", "GPP"), ("spatial", "ET"), ("TA40", "GPP"), ("TA40", "ET")]
DELTA = ["US-Sne", "US-Snf", "US-Tw1", "US-Tw3", "US-Tw4"]
KEY = ["site_id", "date"]
T3W_MIN_GAIN = 0.03


def _md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _now():
    return datetime.now().astimezone().strftime("%Y-%m-%dT%H:%M:%S%z")


def per_tower_rmse(df, pred="xgb_mean"):
    e = (df["y"].to_numpy(float) - df[pred].to_numpy(float)) ** 2
    s = pd.Series(e).groupby(df["site_id"].to_numpy(), sort=True).mean()
    return pd.DataFrame({"site_id": s.index, "rmse": np.sqrt(s.to_numpy())})


def floored_table(iv, arm, lo, hi):
    f = iv[["site_id", "y"]].copy()
    lc.add_arm(f, arm, lo, hi)
    return f, lc.per_site_arm_floored(f, arm)


def unfloored_table(iv, lo_col, hi_col):
    return mt.per_site_table(iv, "site_id", "y", lo_col, hi_col)


def t3w_cell(test_b, iv_e, n_boot, seed, cmap):
    """test_b: base test predictions WITH y (aligned to iv_e by KEY); iv_e: emb intervals with lo_A9/hi_A9 and y.
    Returns (per-site frame for EmbA9 / BaseWM / BaseA9-free, contrast rows, info)."""
    assert test_b[KEY].equals(iv_e[KEY]), "base test rows and emb intervals are not aligned"
    assert np.allclose(test_b["y"].to_numpy(float), iv_e["y"].to_numpy(float)), "y differs between base and emb rows"
    fe, pe = floored_table(iv_e, "EmbA9", iv_e["lo_A9"].to_numpy(float), iv_e["hi_A9"].to_numpy(float))
    target = lc.mean_floored_width(fe, "EmbA9")
    lo, hi, c, bad = lc.width_matched_floored(test_b.drop(columns=["y"]), target)
    fw = test_b[["site_id", "y"]].copy()
    fw["lo_BaseWM"], fw["hi_BaseWM"], fw["empty_BaseWM"] = lo, hi, bad
    pw = lc.per_site_arm_floored(fw, "BaseWM")
    err = abs(lc.mean_floored_width(fw, "BaseWM") - target)
    rows = []
    for col in ["coverage", "mean_width", "interval_score"]:
        d, a, b = mt.paired_site_bootstrap(pw, pe, col, n_boot=n_boot, seed=seed)
        _, ga, gb = ct.cluster_bootstrap_paired(pw, pe, col, cmap, n_boot=n_boot, seed=seed)
        rows.append(("BaseWM", "EmbA9", col, d, a, b, ga, gb))
    pw_s, pe_s = pw.sort_values("site_id").reset_index(drop=True), pe.sort_values("site_id").reset_index(drop=True)
    ca, cb = pw_s["coverage"].to_numpy(float), pe_s["coverage"].to_numpy(float)
    codes, _ = pd.factorize(pw_s["site_id"].map(cmap))
    site = lc.paired_cell_stats(ca, cb, None, n_boot, seed)
    geo = lc.paired_cell_stats(ca, cb, codes, n_boot, seed)
    for k in lc.CELL_STATS:
        rows.append(("BaseWM", "EmbA9", k, site[k][0], site[k][1], site[k][2], geo[k][1], geo[k][2]))
    dl = [s for s in DELTA if s in set(pe_s["site_id"])]
    info = {"target_width": target, "wm_c": c, "wm_abs_err": err, "n_bad_wm": int(np.sum(bad)),
            "delta_sites": dl,
            "delta_cov_emb": float(pe_s[pe_s.site_id.isin(dl)]["coverage"].mean()) if dl else float("nan"),
            "delta_cov_wm": float(pw_s[pw_s.site_id.isin(dl)]["coverage"].mean()) if dl else float("nan"),
            "delta_width_emb": float(pe_s[pe_s.site_id.isin(dl)]["mean_width"].mean()) if dl else float("nan"),
            "delta_width_wm": float(pw_s[pw_s.site_id.isin(dl)]["mean_width"].mean()) if dl else float("nan"),
            "cov_emb": float(pe_s["coverage"].mean()), "cov_wm": float(pw_s["coverage"].mean())}
    return pd.concat([pe, pw], ignore_index=True), rows, info


def t1c_cell(cal_b, cal_e, n_boot, seed, cmap):
    m = cal_b[KEY + ["y", "xgb_mean"]].merge(cal_e[KEY + ["y", "xgb_mean"]], on=KEY, suffixes=("_b", "_e"), validate="1:1")
    assert len(m) == len(cal_b) == len(cal_e), "calibration rows do not align one to one"
    assert np.allclose(m["y_b"], m["y_e"]), "y differs between base and emb calibration rows"
    rb = per_tower_rmse(m.rename(columns={"y_b": "y", "xgb_mean_b": "xgb_mean"}))
    re_ = per_tower_rmse(m.rename(columns={"y_e": "y", "xgb_mean_e": "xgb_mean"}))
    d, a, b = mt.paired_site_bootstrap(rb, re_, "rmse", n_boot=n_boot, seed=seed)
    _, ga, gb = ct.cluster_bootstrap_paired(rb, re_, "rmse", cmap, n_boot=n_boot, seed=seed)
    better = float((re_.sort_values("site_id")["rmse"].to_numpy() < rb.sort_values("site_id")["rmse"].to_numpy()).mean())
    return ("base", "emb", "calib_rmse", d, a, b, ga, gb), {"n_towers": int(len(rb)), "rmse_base": float(rb.rmse.mean()),
                                                             "rmse_emb": float(re_.rmse.mean()), "share_emb_better": better}


def selftest():
    rng = np.random.default_rng(0)
    rows = []
    for s in range(12):
        for t in range(40):
            rows.append((f"S{s:02d}", f"2020-01-{t + 1:02d}" if t < 31 else f"2020-02-{t - 30:02d}"))
    df = pd.DataFrame(rows, columns=KEY)
    df["y"] = rng.normal(size=len(df))
    df["qrf_q05"], df["qrf_q95"], df["xgb_mean"] = -1.2, 1.2, 0.0
    iv = df[KEY + ["y"]].copy()
    iv["lo_A9"], iv["hi_A9"] = df["qrf_q05"] - 0.3, df["qrf_q95"] + 0.3
    cmap = {s: s for s in df.site_id.unique()}
    ps, rows_, info = t3w_cell(df.copy(), iv, 200, 0, cmap)
    assert info["wm_abs_err"] < 1e-9 and abs(info["wm_c"] - 0.3) < 1e-6, info
    cov = [r for r in rows_ if r[2] == "coverage"][0]
    assert abs(cov[3]) < 1e-12, cov                      # identical intervals -> zero contrast
    cal_e = df.copy()
    cal_e["xgb_mean"] = df["y"] * 0.5                    # emb predicts half the response: smaller RMSE everywhere
    r, inf = t1c_cell(df.copy(), cal_e, 200, 0, cmap)
    assert r[3] < 0 and r[5] < 0 and inf["share_emb_better"] == 1.0, (r, inf)
    print("SELFTEST PASS (width match recovers c = 0.3; identical intervals give a zero contrast; planted RMSE gain detected)")


def main():
    if os.environ.get("FC_SELFTEST_ONLY", "0") == "1":
        selftest()
        return 0
    selftest()
    root = Path(os.environ.get("FC_ROOT", "."))
    out_root = Path(os.environ.get("FC_OUT_ROOT", str(root / "runs/stage04f")))
    n_boot = int(os.environ.get("FC_N_BOOT", "4000"))
    if (out_root / "read.txt").exists():
        sys.exit(f"REFUSE: {out_root / 'read.txt'} exists")
    sites_all = pd.read_csv(root / "data/daily/sites.csv")
    print(f"== stage 04f == root={root} out={out_root} n_boot={n_boot} start={_now()}", flush=True)
    lines, man = [], {"design": "04f", "n_boot": n_boot, "cells": {}}
    t3w_ok = None
    for sc, tg in TASKS:
        cell = f"{sc}_{tg}"
        p_b, p_e = root / f"runs/stage02/{cell}/preds.parquet", root / f"runs/stage02_emb/{cell}/preds.parquet"
        i_b, i_e = root / f"runs/stage03/{cell}/intervals.parquet", root / f"runs/stage03_emb/{cell}/intervals.parquet"
        cols = KEY + ["role", "y", "xgb_mean", "qrf_q05", "qrf_q95"]
        pb, pe = pd.read_parquet(p_b, columns=cols), pd.read_parquet(p_e, columns=cols)
        ivb = pd.read_parquet(i_b, columns=KEY + ["y", "lo_A9", "hi_A9"])
        ive = pd.read_parquet(i_e, columns=KEY + ["y", "lo_A9", "hi_A9"])
        man["cells"][cell] = {str(p): _md5(p) for p in (p_b, p_e, i_b, i_e)}
        # known answers: A9 per tower vs stage 03 per_site.csv (unfloored layout of stage 03)
        for tag, iv, ps_path in (("base", ivb, root / f"runs/stage03/{cell}/per_site.csv"),
                                 ("emb", ive, root / f"runs/stage03_emb/{cell}/per_site.csv")):
            mine = unfloored_table(iv, "lo_A9", "hi_A9").sort_values("site_id").reset_index(drop=True)
            ref = pd.read_csv(ps_path)
            ref = ref[ref["arm"] == "A9"].sort_values("site_id").reset_index(drop=True)
            assert mine["site_id"].tolist() == ref["site_id"].tolist(), f"{cell} {tag}: tower sets differ"
            dc = float(np.max(np.abs(mine["coverage"].to_numpy() - ref["coverage"].to_numpy())))
            dw = float(np.max(np.abs(mine["mean_width"].to_numpy() - ref["mean_width"].to_numpy())))
            ok = dc < 1e-9 and dw < 1e-9
            lines.append(f"REPRO {cell} {tag} A9 per-tower coverage max diff {dc:.1e} width max diff {dw:.1e} -> {'PASS' if ok else 'FAIL'}")
            if not ok:
                print("\n".join(lines), flush=True)
                sys.exit("REPRO FAIL: stop")
        tb = pb[pb["role"] == "test"].drop(columns=["role"])
        rt_b, rt_e = per_tower_rmse(tb), per_tower_rmse(pe[pe["role"] == "test"])
        lines.append(f"REPRO {cell} test-tower mean per-site RMSE base {rt_b.rmse.mean():.4g} emb {rt_e.rmse.mean():.4g} (04e log)")
        test_b = ive[KEY].merge(tb, on=KEY, how="left", validate="1:1")
        assert test_b["xgb_mean"].notna().all(), f"{cell}: emb interval rows without base predictions"
        test_sites = sorted(ive["site_id"].unique())
        cmap_t = ct.geo_clusters(sites_all, test_sites, 50.0)
        ps, rows, info = t3w_cell(test_b[KEY + ["y", "qrf_q05", "qrf_q95", "xgb_mean"]], ive, n_boot, 0, cmap_t)
        cal_b, cal_e = pb[pb["role"] == "calib"], pe[pe["role"] == "calib"]
        cal_sites = sorted(cal_b["site_id"].unique())
        cmap_c = ct.geo_clusters(sites_all, cal_sites, 50.0)
        r1, i1 = t1c_cell(cal_b, cal_e, n_boot, 0, cmap_c)
        rows.append(r1)
        out_dir = out_root / cell
        out_dir.mkdir(parents=True, exist_ok=True)
        ps.to_csv(out_dir / "per_site.csv", index=False)
        con = pd.DataFrame(rows, columns=["first", "second", "column", "delta", "ci_lo", "ci_hi", "ci_lo_geo", "ci_hi_geo"])
        con.to_csv(out_dir / "contrasts.csv", index=False)
        man["cells"][cell].update({"t3w": info, "t1c": i1})
        for r in rows:
            lines.append(f"{cell:12s} {r[1]} - {r[0]} {r[2]:18s} {r[3]:+.4g} site CI [{r[4]:+.4g},{r[5]:+.4g}] "
                         f"50-km [{r[6]:+.4g},{r[7]:+.4g}]")
        lines.append(f"{cell:12s} width match: target {info['target_width']:.4f} c {info['wm_c']:+.4f} err {info['wm_abs_err']:.1e} "
                     f"bad {info['n_bad_wm']}; coverage emb A9 {info['cov_emb']:.4f} base_wm {info['cov_wm']:.4f}")
        lines.append(f"{cell:12s} T1c calibration towers n={i1['n_towers']} RMSE base {i1['rmse_base']:.4g} emb {i1['rmse_emb']:.4g} "
                     f"share of towers better with emb {i1['share_emb_better']:.3f}")
        if cell == "spatial_GPP":
            gain = info["delta_cov_emb"] - info["delta_cov_wm"]
            t3w_ok = bool(gain >= T3W_MIN_GAIN)
            lines.append(f"T3w {'PASS' if t3w_ok else 'FAIL'} -- spatial GPP Delta ({', '.join(info['delta_sites'])}) coverage emb A9 "
                         f"{info['delta_cov_emb']:.3f} vs width-matched base {info['delta_cov_wm']:.3f} (gain {gain:+.3f}, need >= "
                         f"+{T3W_MIN_GAIN:.2f}); Delta width emb {info['delta_width_emb']:.3f} vs {info['delta_width_wm']:.3f}")
        print("\n".join(lines[-(len(rows) + 4):]), flush=True)
    man["t3w_pass"] = t3w_ok
    man["finished"] = _now()
    out_root.mkdir(parents=True, exist_ok=True)
    with open(out_root / "manifest.json", "w") as f:
        json.dump(man, f, indent=1, default=float)
    with open(out_root / "read.txt", "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"WROTE {out_root / 'read.txt'}\nEND {_now()}", flush=True)
    return 0


if __name__ == "__main__":
    try:
        _rc = main() or 0
    except SystemExit as e:
        _rc = e.code if isinstance(e.code, int) else 1
        if not isinstance(e.code, int) and e.code is not None:
            print(e.code, flush=True)
    except BaseException:
        traceback.print_exc()
        _rc = 1
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(_rc)
