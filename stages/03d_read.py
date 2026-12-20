"""Stage 03d reader: REPRO against stage 03c (values and row counts), then E1-E5 mechanically, each
with the arms and cells it scores. Reads FC_RUN_ROOT (default runs/stage03d) and FC_REPRO_ROOT (default runs/stage03c).
Prints to stdout; the job tees it to read_03d.txt. Exit 1 if REPRO fails."""
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from fluxcp import evaluate as ev  # noqa: E402

CAVEAT = ("The RLCP guarantee is for exchangeable points; towers-as-groups with site-equal masses is an unproved "
          "combination (design note), so validity is checked empirically (E3) and by the simulation known answer.")
REPRO_ARMS = ["A4", "A9", "A8", "A8q"]
FAMILIES = [("A8", "A8_wm", "A8q", "A8q_wm"), ("A8r", "A8r_wm", "A8qr", "A8qr_wm")]
GEO_WM = [("A8", "A8_wm"), ("A8q", "A8q_wm"), ("A8r", "A8r_wm"), ("A8qr", "A8qr_wm")]
DELTA = ["US-Sne", "US-Snf", "US-Tw1", "US-Tw3", "US-Tw4"]
E4_ARMS = ["A4", "A8", "A8_wm", "A8r", "A8r_wm", "A9", "A8q", "A8q_wm", "A8qr", "A8qr_wm"]
TOL = 1e-9
SPATIAL_GPP = ("spatial", "GPP")


def cn(c):
    return f"{c[0]}_{c[1]}"


def repro(run_root, repro_root, cells):
    worst, ok = 0.0, True
    for c in cells:
        n_ = cn(c)
        for fname, keys in (("per_site.csv", ["arm", "site_id"]), ("summary.csv", ["arm", "metric"])):
            new = pd.read_csv(run_root / n_ / fname)
            old = pd.read_csv(repro_root / n_ / fname)
            new = new[new["arm"].isin(REPRO_ARMS)]
            old = old[old["arm"].isin(REPRO_ARMS)]
            if fname == "summary.csv":  # the new summary has extra metrics (mean_deficit, share_below_080)
                new = new[new["metric"].isin(set(old["metric"]))]
            cn_, co_ = new.groupby("arm").size().to_dict(), old.groupby("arm").size().to_dict()
            if cn_ != co_ or set(REPRO_ARMS) - set(cn_):
                print(f"REPRO {n_} {fname}: ROW COUNT MISMATCH new={cn_} old={co_}")
                ok = False
                continue
            m = new.merge(old, on=keys, suffixes=("", "_old"), how="outer", indicator=True)
            if (m["_merge"] != "both").any():
                print(f"REPRO {n_} {fname}: key mismatch ({int((m['_merge'] != 'both').sum())} rows)")
                ok = False
                continue
            val_cols = [c_ for c_ in new.columns if c_ not in keys and c_ + "_old" in m.columns and pd.api.types.is_numeric_dtype(m[c_])]
            w = 0.0
            for col in val_cols:
                d = (m[col] - m[col + "_old"]).abs().max(skipna=True)
                nan_mismatch = (m[col].isna() != m[col + "_old"].isna()).any()
                if nan_mismatch:
                    w = np.inf
                w = max(w, 0.0 if pd.isna(d) else float(d))
            worst = max(worst, w)
            print(f"REPRO {n_} {fname}: arms {sorted(cn_)} rows per arm {cn_} max abs diff {w:.2e}")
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
    run_root = Path(os.environ.get("FC_RUN_ROOT", str(root / ("runs/stage03d_dry" if allow else "runs/stage03d"))))
    repro_root = Path(os.environ.get("FC_REPRO_ROOT", str(root / "runs/stage03c")))
    print(f"== stage 03d read == run_root={run_root} repro_root={repro_root} allow_dry={allow}")
    print("CAVEAT " + CAVEAT)
    cells = {}
    for c in ev.CELLS:
        d = run_root / cn(c)
        if not (d / "manifest.json").exists():
            sys.exit(f"MISSING {d / 'manifest.json'}")
        man = json.loads((d / "manifest.json").read_text())
        if (man.get("dry") or man.get("fake_quantile_models")) and not allow:
            sys.exit(f"REFUSE: {d} has dry={man.get('dry')} fake={man.get('fake_quantile_models')}; set FC_ALLOW_DRY=1")
        print(f"PROVENANCE {cn(c)} input_preds_md5={man.get('input_preds_md5')} n_test_sites={man.get('n_test_sites')} "
              f"n_clusters={man.get('n_clusters_50km')} h_km={man.get('h_km_by_ess_target')} "
              f"rlcp_fallbacks={man.get('rlcp_fallback_counts')} finished={man.get('finished_utc')}")
        cells[c] = {k: pd.read_csv(d / f"{k}.csv") for k in ("summary", "contrasts", "per_site", "seeds")}

    if not repro(run_root, repro_root, cells):
        sys.exit("REPRO FAIL: stop")

    print("\ncell arm cov_site [site CI] mean_deficit p10 share<0.80 width")
    for c, v in cells.items():
        for a in sorted(set(v["summary"]["arm"]), key=list(v["summary"]["arm"]).index):
            s = v["summary"]
            r = s[(s["arm"] == a) & (s["metric"] == "site_weighted_coverage")].iloc[0]
            print(f"{cn(c):<12}{a:<9} {r['estimate']:.3f} [{r['ci_lo']:.3f},{r['ci_hi']:.3f}] D={get(s, a, 'mean_deficit'):.4f} "
                  f"p10={get(s, a, 'p10_site_coverage'):.3f} sh80={get(s, a, 'share_below_080'):.3f} w={get(s, a, 'mean_width'):.4g}")

    # ---------------- E1
    print("\nE1 (co-primary, spatial GPP): D(G) - D(G_wm) < 0 with the site-bootstrap CI below 0; each read on its own")
    print(f"  scores arms A8r vs A8r_wm and A8qr vs A8qr_wm; cell spatial_GPP only; D = mean over towers of max(0, 0.90 - coverage)")
    if SPATIAL_GPP in cells:
        for g, wm in (("A8r", "A8r_wm"), ("A8qr", "A8qr_wm")):
            est, ci, gci = neg_diff(con(cells[SPATIAL_GPP]["contrasts"], g, wm, "mean_deficit"))
            ok = bool(est < 0 and ci[1] < 0)
            print(f"  E1[{g} vs {wm}] {'PASS' if ok else 'FAIL'}: D({g}) - D({wm}) = {est:+.4f} site CI [{ci[0]:+.4f},{ci[1]:+.4f}] "
                  f"50-km CI [{gci[0]:+.4f},{gci[1]:+.4f}]")
            if not ok:
                print(f"    FALSIFIER FIRED for {g}: CI includes 0 or is above 0 -> locality claim withdrawn for this family")
    else:
        print("  E1 NOT SCORED: spatial_GPP not read")

    # ---------------- E2
    print("\nE2 (secondary): the same D contrasts for A8 vs A8_wm and A8q vs A8q_wm in spatial GPP, and for all four pairs "
          "in spatial ET, TA40 GPP, TA40 ET; PASS = site CI below 0")
    for c in cells:
        pairs = [p for p in GEO_WM if c != SPATIAL_GPP or p[0] in ("A8", "A8q")]
        for g, wm in pairs:
            est, ci, gci = neg_diff(con(cells[c]["contrasts"], g, wm, "mean_deficit"))
            ok = bool(est < 0 and ci[1] < 0)
            print(f"  E2 {cn(c)} [{g} vs {wm}] {'PASS' if ok else 'FAIL'}: D({g}) - D({wm}) = {est:+.4f} "
                  f"[{ci[0]:+.4f},{ci[1]:+.4f}] 50-km [{gci[0]:+.4f},{gci[1]:+.4f}]")
    print("  E2 descriptive, every pair in every cell, G minus G_wm (p10: positive = geographic arm higher; share below 0.80: negative = geographic arm lower), site CI and 50-km CI:")
    for c in cells:
        for g, wm in GEO_WM:
            for col, label in (("p10_site_coverage", "p10 coverage (higher is better)"), ("share_below_080", "share below 0.80")):
                r = con(cells[c]["contrasts"], g, wm, col)
                print(f"    {cn(c)} {g}-{wm} {label}: {-r['delta'] + 0.0:+.4f} [{-r['ci_hi'] + 0.0:+.4f},{-r['ci_lo'] + 0.0:+.4f}] "
                      f"50-km [{-r['ci_hi_geo'] + 0.0:+.4f},{-r['ci_lo_geo'] + 0.0:+.4f}]")

    # ---------------- E3
    print("\nE3 (validity): A8r and A8qr site-weighted coverage in [0.87, 0.93] in all 4 cells, and below A8/A8q's in every "
          "cell where A8/A8q exceed 0.93")
    print("  scores arms A8r, A8qr (band) and A8r vs A8, A8qr vs A8q (ordering); all 4 cells")
    ok3 = True
    for c, v in cells.items():
        s = v["summary"]
        for a, ref in (("A8r", "A8"), ("A8qr", "A8q")):
            cv, rv = get(s, a, "site_weighted_coverage"), get(s, ref, "site_weighted_coverage")
            band = 0.87 - TOL <= cv <= 0.93 + TOL
            order = (cv < rv) if rv > 0.93 else True
            ok3 &= band and order
            print(f"  {cn(c)} {a}={cv:.4f} {'in' if band else 'OUT OF'} band; {ref}={rv:.4f}"
                  + (f" exceeds 0.93, {a} below it: {order}" if rv > 0.93 else " (not above 0.93, ordering not required)"))
    print(f"E3 {'PASS' if ok3 else 'FAIL'}")

    # ---------------- E4
    print("\nE4 (descriptive, no criterion): Delta-5 tower coverage, arms " + " ".join(E4_ARMS))
    for c, v in cells.items():
        ps = v["per_site"]
        dd = ps[ps["site_id"].isin(DELTA) & ps["arm"].isin(E4_ARMS)]
        if not len(dd):
            print(f"  {cn(c)}: no Delta towers present")
            continue
        t = dd.pivot(index="site_id", columns="arm", values="coverage")[E4_ARMS]
        print(f"  {cn(c)}: n Delta towers = {len(t)}")
        print("    site      " + " ".join(f"{a:>8}" for a in E4_ARMS))
        for sid, r in t.iterrows():
            print(f"    {sid:<9} " + " ".join(f"{x:8.3f}" for x in r))
        print(f"    {'mean':<9} " + " ".join(f"{x:8.3f}" for x in t.mean()))

    # ---------------- E5
    print("\nE5 (randomness): range over seeds 0-19 of site-weighted coverage <= 0.02 for A8r and A8qr in every cell (reported either way)")
    ok5 = True
    for c, v in cells.items():
        sd = v["seeds"]
        for a in ("A8r", "A8qr"):
            x = sd[sd["arm"] == a]["site_weighted_coverage"]
            rng_ = float(x.max() - x.min())
            ok5 &= (len(x) == 20) and rng_ <= 0.02 + TOL
            print(f"  {cn(c)} {a}: n_seeds={len(x)} range={rng_:.4f} min={x.min():.4f} max={x.max():.4f} "
                  f"deficit range={float(sd[sd['arm'] == a]['mean_deficit'].max() - sd[sd['arm'] == a]['mean_deficit'].min()):.4f}")
    print(f"E5 {'PASS' if ok5 else 'FAIL'}")


if __name__ == "__main__":
    main()
