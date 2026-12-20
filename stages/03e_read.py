"""Stage 03e reader: REPRO of A8q and A8q_k10 against stage 03c (values and row counts), then E1-E5
mechanically, each naming the arms and cells it scores. Reads FC_RUN_ROOT (default runs/stage03e) and FC_REPRO_ROOT (default
runs/stage03c). Prints to stdout; the job tees it to read_03e.txt. Exit 1 if REPRO fails."""
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from fluxcp import evaluate as ev  # noqa: E402

CAVEAT = ("RLCP arms (A8qr_d, A8qer_d) are evaluated empirically, no guarantee claimed: per-day draws make the randomisation "
          "faithful per test point but grouped masses, a calibration-derived bandwidth, fold-fit vs full-fit scores, geographic "
          "shift and the fallback keep the theorem from carrying over.")
REPRO_ARMS = ["A8q", "A8q_k10"]
G7 = ["A8q", "A8q_k10", "A8qe", "A8qc", "A8qs", "A8qr_d", "A8qer_d"]
ALL14 = G7 + [g + "_wm" for g in G7]
DELTA = ["US-Sne", "US-Snf", "US-Tw1", "US-Tw3", "US-Tw4"]
TOL = 1e-9
SPATIAL_GPP = ("spatial", "GPP")
N_SEEDS = 5


def cn(c):
    return f"{c[0]}_{c[1]}"


COV_METRICS = {"site_weighted_coverage", "p10_site_coverage", "share_sites_below"}


def _cmp(new, old, keys, cols=None):
    """Max abs diff over numeric columns shared by new and old (or `cols`), after an outer merge on keys; inf on any key or
    NaN-pattern mismatch. Returns (diff, row_counts_new, row_counts_old)."""
    cn_, co_ = new.groupby("arm").size().to_dict(), old.groupby("arm").size().to_dict()
    if cn_ != co_ or set(REPRO_ARMS) - set(cn_):
        return np.inf, cn_, co_
    m = new.merge(old, on=keys, suffixes=("", "_old"), how="outer", indicator=True)
    if (m["_merge"] != "both").any():
        return np.inf, cn_, co_
    cols = cols or [c_ for c_ in new.columns if c_ not in keys and c_ + "_old" in m.columns
                    and pd.api.types.is_numeric_dtype(m[c_])]
    w = 0.0
    for col in cols:
        if (m[col].isna() != m[col + "_old"].isna()).any():
            return np.inf, cn_, co_
        d = (m[col] - m[col + "_old"]).abs().max(skipna=True)
        w = max(w, 0.0 if pd.isna(d) else float(d))
    return w, cn_, co_


def repro(run_root, repro_root, cells):
    """ amendment 1 (registered before the run). (a) Construction: 03c's own signed-width scoring of A8q and
    A8q_k10 (per_site_repro_unfloored.csv) equals runs/stage03c per_site.csv on every column to 1e-9, row counts equal.
    (b) Scoring: the floored per_site coverage and the coverage-based summary metrics equal 03c to 1e-9 (flooring cannot
    change coverage: an inverted interval covers nothing either way). Width differences that flooring causes are reported
    with the count of inverted days, not scored as REPRO failures."""
    worst, ok = 0.0, True
    for c in cells:
        n_ = cn(c)
        old_ps = pd.read_csv(repro_root / n_ / "per_site.csv")
        old_ps = old_ps[old_ps["arm"].isin(REPRO_ARMS)]
        u = pd.read_csv(run_root / n_ / "per_site_repro_unfloored.csv")
        w_a, cn_, co_ = _cmp(u[u["arm"].isin(REPRO_ARMS)], old_ps, ["arm", "site_id"])
        print(f"REPRO {n_} construction (signed widths, all columns): rows per arm {cn_} vs {co_} max abs diff {w_a:.2e}")
        if cn_ != co_ or set(REPRO_ARMS) - set(cn_):
            print(f"REPRO {n_}: ROW COUNT MISMATCH new={cn_} old={co_}")
        new_ps = pd.read_csv(run_root / n_ / "per_site.csv")
        new_ps = new_ps[new_ps["arm"].isin(REPRO_ARMS)]
        w_b, _, _ = _cmp(new_ps, old_ps, ["arm", "site_id"], cols=["n_days", "coverage"])
        print(f"REPRO {n_} floored coverage: max abs diff {w_b:.2e}")
        new_s = pd.read_csv(run_root / n_ / "summary.csv")
        old_s = pd.read_csv(repro_root / n_ / "summary.csv")
        new_s = new_s[new_s["arm"].isin(REPRO_ARMS) & new_s["metric"].isin(COV_METRICS)]
        old_s = old_s[old_s["arm"].isin(REPRO_ARMS) & old_s["metric"].isin(COV_METRICS)]
        w_c, _, _ = _cmp(new_s, old_s, ["arm", "metric"])
        print(f"REPRO {n_} coverage summary ({sorted(COV_METRICS)}): max abs diff {w_c:.2e}")
        worst = max(worst, w_a, w_b, w_c)
        fiv = run_root / n_ / "intervals.parquet"
        if fiv.exists():
            cols = [f"{k}_{a}" for a in REPRO_ARMS for k in ("raw_lo", "raw_hi")]
            iv = pd.read_parquet(fiv, columns=cols)
            inv = {a: int((iv[f"raw_hi_{a}"] < iv[f"raw_lo_{a}"]).sum()) for a in REPRO_ARMS}
            wd = float((new_ps.set_index(["arm", "site_id"])["mean_width"]
                        - old_ps.set_index(["arm", "site_id"])["mean_width"]).abs().max())
            print(f"REPRO NOTE {n_}: inverted days {inv}; floored vs signed per-site mean width max abs diff {wd:.2e}")
    ok = ok and worst <= TOL
    print(f"REPRO max abs diff {worst:.2e} vs {repro_root} -> {'PASS' if ok else 'FAIL'}")
    return ok


def get(s, arm, metric):
    return ev.get(s, arm, metric)


def con(t, a, b, col):
    r = t[(t["first"] == a) & (t["second"] == b) & (t["column"] == col)]
    return r.iloc[0]


def neg_diff(r):
    """D(first) - D(second) = -(second - first): estimate and CIs (site, 50-km cluster)."""
    return -r["delta"] + 0.0, (-r["ci_hi"] + 0.0, -r["ci_lo"] + 0.0), (-r["ci_hi_geo"] + 0.0, -r["ci_lo_geo"] + 0.0)


def main():
    allow = os.environ.get("FC_ALLOW_DRY", "0") == "1"
    root = Path(os.environ.get("FC_ROOT", "."))
    run_root = Path(os.environ.get("FC_RUN_ROOT", str(root / ("runs/stage03e_dry" if allow else "runs/stage03e"))))
    repro_root = Path(os.environ.get("FC_REPRO_ROOT", str(root / "runs/stage03c")))
    print(f"== stage 03e read == run_root={run_root} repro_root={repro_root} allow_dry={allow}")
    print("CAVEAT " + CAVEAT)
    cells = {}
    for c in ev.CELLS:
        d = run_root / cn(c)
        if not (d / "manifest.json").exists():
            sys.exit(f"MISSING {d / 'manifest.json'}")
        man = json.loads((d / "manifest.json").read_text())
        if (man.get("dry") or man.get("fake_quantile_models")) and not allow:
            sys.exit(f"REFUSE: {d} has dry={man.get('dry')} fake={man.get('fake_quantile_models')}; set FC_ALLOW_DRY=1")
        print(f"PROVENANCE {cn(c)} input_preds_md5={man.get('input_preds_md5')} emb_md5={man.get('input_emb_daily_md5')} "
              f"n_test_sites={man.get('n_test_sites')} n_clusters={man.get('n_clusters_50km')} h={man.get('h_by_arm')} "
              f"empty_days={man.get('empty_days')} fallback_days={man.get('fallback_days')} "
              f"calib_without_vector={ {k: len(v) for k, v in man.get('calibration_without_vector', {}).items()} } "
              f"test_without_vector={man.get('test_without_vector')} finished={man.get('finished_utc')}")
        cells[c] = {k: pd.read_csv(d / f"{k}.csv") for k in ("summary", "contrasts", "per_site", "seeds")}
        cells[c]["calib"] = json.loads((d / "calib.json").read_text())

    if not repro(run_root, repro_root, cells):
        sys.exit("REPRO FAIL: stop")

    print("\ncell arm cov_site [site CI] mean_deficit p10 share<0.80 width")
    for c, v in cells.items():
        s = v["summary"]
        for a in dict.fromkeys(s["arm"]):
            r = s[(s["arm"] == a) & (s["metric"] == "site_weighted_coverage")].iloc[0]
            print(f"{cn(c):<12}{a:<11} {r['estimate']:.3f} [{r['ci_lo']:.3f},{r['ci_hi']:.3f}] D={get(s, a, 'mean_deficit'):.4f} "
                  f"p10={get(s, a, 'p10_site_coverage'):.3f} sh80={get(s, a, 'share_below_080'):.3f} w={get(s, a, 'mean_width'):.4g}")

    # ---------------- E1
    print("\nE1 (co-primary, spatial GPP): D(A8qe) - D(A8qe_wm) < 0 with the site-bootstrap CI below 0")
    print("  scores arms A8qe vs A8qe_wm; cell spatial_GPP only; D = mean over towers of max(0, 0.90 - coverage)")
    if SPATIAL_GPP in cells:
        est, ci, gci = neg_diff(con(cells[SPATIAL_GPP]["contrasts"], "A8qe", "A8qe_wm", "mean_deficit"))
        ok = bool(est < 0 and ci[1] < 0)
        print(f"E1 {'PASS' if ok else 'FAIL'}: D(A8qe) - D(A8qe_wm) = {est:+.4f} site CI [{ci[0]:+.4f},{ci[1]:+.4f}] "
              f"50-km CI [{gci[0]:+.4f},{gci[1]:+.4f}]")
        if not ok:
            print("  FALSIFIER FIRED: CI includes 0 or is above 0 -> at equal width, embedding-space weighting does not move coverage "
                  "toward failing towers; the claim is withdrawn")
    else:
        print("  E1 NOT SCORED: spatial_GPP not read")

    # ---------------- E2
    print("\nE2 (identification, spatial GPP): [D(A8qs) - D(A8qs_wm)] - [D(A8qe) - D(A8qe_wm)] > 0 with the site CI above 0, paired by tower")
    print("  scores arms A8qs, A8qs_wm, A8qe, A8qe_wm; cell spatial_GPP only")
    if SPATIAL_GPP in cells:
        t = cells[SPATIAL_GPP]["contrasts"]
        r = con(t, "A8qe", "A8qs", "D_gain_diff")
        ge, _, _ = neg_diff(con(t, "A8qe", "A8qe_wm", "mean_deficit"))
        gs, _, _ = neg_diff(con(t, "A8qs", "A8qs_wm", "mean_deficit"))
        ok = bool(r["delta"] > 0 and r["ci_lo"] > 0)
        print(f"E2 {'PASS' if ok else 'FAIL'}: gain diff = {r['delta']:+.4f} site CI [{r['ci_lo']:+.4f},{r['ci_hi']:+.4f}] "
              f"50-km CI [{r['ci_lo_geo']:+.4f},{r['ci_hi_geo']:+.4f}]  (D(A8qe)-D(A8qe_wm) = {ge:+.4f}; D(A8qs)-D(A8qs_wm) = {gs:+.4f})")
        if not ok:
            print("  FALSIFIER FIRED: the gain is not from the embedding's content")
    else:
        print("  E2 NOT SCORED: spatial_GPP not read")

    # ---------------- E3
    print("\nE3 (descriptive, all 4 cells): D(G) - D(G_wm) with site and 50-km CIs, for G in " + " ".join(G7))
    print("  p10 and share below 0.80 as G minus G_wm (p10: positive = G higher; share: negative = G lower); no criterion")
    for c, v in cells.items():
        for g in G7:
            est, ci, gci = neg_diff(con(v["contrasts"], g, g + "_wm", "mean_deficit"))
            r10, rsh = con(v["contrasts"], g, g + "_wm", "p10_site_coverage"), con(v["contrasts"], g, g + "_wm", "share_below_080")
            print(f"  E3 {cn(c)} [{g} vs {g}_wm] D diff {est:+.4f} [{ci[0]:+.4f},{ci[1]:+.4f}] 50-km [{gci[0]:+.4f},{gci[1]:+.4f}]; "
                  f"p10 {-r10['delta'] + 0.0:+.4f} [{-r10['ci_hi'] + 0.0:+.4f},{-r10['ci_lo'] + 0.0:+.4f}]; "
                  f"share<0.80 {-rsh['delta'] + 0.0:+.4f} [{-rsh['ci_hi'] + 0.0:+.4f},{-rsh['ci_lo'] + 0.0:+.4f}]")

    # ---------------- E4
    print("\nE4 (validity of the per-day randomized arms): A8qr_d and A8qer_d site-weighted coverage in [0.87, 0.93] in all 4 cells, "
          "and range over seeds 0-4 <= 0.01; empty-set and fallback day counts per tower")
    print("  scores arms A8qr_d, A8qer_d; all 4 cells (seed 0 for the band, seeds 0-4 for the range)")
    ok4 = True
    for c, v in cells.items():
        s, sd = v["summary"], v["seeds"]
        for a in ("A8qr_d", "A8qer_d"):
            cv = get(s, a, "site_weighted_coverage")
            x = sd[sd["arm"] == a]["site_weighted_coverage"]
            rng_ = float(x.max() - x.min())
            band = 0.87 - TOL <= cv <= 0.93 + TOL
            rok = len(x) == N_SEEDS and rng_ <= 0.01 + TOL
            ok4 &= band and rok
            row = sd[(sd["arm"] == a) & (sd["seed"] == 0)].iloc[0]
            print(f"  {cn(c)} {a}: cov={cv:.4f} {'in' if band else 'OUT OF'} band; n_seeds={len(x)} range={rng_:.4f} "
                  f"({'ok' if rok else 'EXCEEDS 0.01'}); seed-0 empty_days={int(row['n_empty_days'])} fallback_days={int(row['n_fallback_days'])} "
                  f"site_equal_missing_vector_days={int(row['n_site_equal_missing_vector_days'])}")
            pt = v["calib"]["rlcp_per_day"][a]["per_tower"]
            hot = {k: p for k, p in pt.items() if p["n_empty"] or p["n_fallback"] or p["site_equal_missing_vector"]}
            for k, p in sorted(hot.items()):
                print(f"    tower {k}: days={p['n_days']} empty={p['n_empty']} fallback={p['n_fallback']} "
                      f"site_equal_missing_vector={p['site_equal_missing_vector']}")
            if not hot:
                print("    no tower has empty, fallback or missing-vector days")
    print(f"E4 {'PASS' if ok4 else 'FAIL'}")

    # ---------------- E5
    print("\nE5 (descriptive, no criterion): Delta-5 GPP coverage per tower, arms " + " ".join(ALL14))
    print("  scores all 14 arms and controls; cells spatial_GPP and TA40_GPP")
    for c, v in cells.items():
        if c[1] != "GPP":
            continue
        ps = v["per_site"]
        dd = ps[ps["site_id"].isin(DELTA) & ps["arm"].isin(ALL14)]
        if not len(dd):
            print(f"  {cn(c)}: no Delta towers present")
            continue
        t = dd.pivot(index="site_id", columns="arm", values="coverage")[ALL14]
        print(f"  {cn(c)}: n Delta towers = {len(t)}")
        print("    site      " + " ".join(f"{a:>10}" for a in ALL14))
        for sid, r in t.iterrows():
            print(f"    {sid:<9} " + " ".join(f"{x:10.3f}" for x in r))
        print(f"    {'mean':<9} " + " ".join(f"{x:10.3f}" for x in t.mean()))


if __name__ == "__main__":
    # Exit explicitly: after a parquet read, pyarrow's thread pool can deadlock in interpreter finalisation on an error exit
    # (seen locally: the reader hung in ThreadPool::Shutdown after sys.exit("REPRO FAIL")). Flush, then os._exit with the code.
    import traceback
    try:
        main()
        _rc = 0
    except SystemExit as _e:
        if isinstance(_e.code, str):
            print(_e.code, file=sys.stderr)
            _rc = 1
        else:
            _rc = int(_e.code or 0)
    except BaseException:
        traceback.print_exc()
        _rc = 1
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(_rc)
