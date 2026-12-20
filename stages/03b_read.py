"""Stage 03b reader: prints Q1-Q4 mechanically, plus the Delta-tower and Southeast descriptive
tables. Reads only runs/stage03b/<cell>/ (or FC_OUT_ROOT)."""
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from fluxcp import evaluate as ev  # noqa: E402

DELTA = ["US-Sne", "US-Snf", "US-Tw1", "US-Tw3", "US-Tw4"]
SOUTHEAST = ["US-Akn", "US-HB1", "US-HB2", "US-HB3", "US-NC4", "US-RGA", "US-SP1", "US-xDL", "US-xDS", "US-xJE", "US-xTA"]
# Q1 is scored on the matched pairs (same fold-k threshold, only the test predictor differs). The A-vs-S/C
# pairs differ in calibration size too (S/B: 16-17 sites, threshold at ~0.90*(K+1)/K), so they are printed, not scored.
Q1_PAIRS = [("S4", "B4"), ("S9", "B9")]
DESCRIPTIVE_PAIRS = [("A4", "S4"), ("A4", "C4"), ("A9", "S9"), ("A9", "C9"), ("A4", "B4"), ("A9", "B9")]
BAND = 0.03
TOL = 1e-12
READ_ARMS = ["A0", "A1", "A4", "A9", "A7", "C4", "C9"]
A8_SETS = [("k=20 (primary)", "A8", "A8q"), ("k=10", "A8_k10", "A8q_k10"), ("k=40", "A8_k40", "A8q_k40")]
ALL_ARMS = ["A0", "A1", "A4", "A5", "A9", "S4", "S5", "S9", "B4", "B5", "B9", "C4", "C9", "A7", "A0w", "A8", "A8_k10", "A8_k40",
            "A8q", "A8q_k10", "A8q_k40", "A8u", "A8qu", "A8g", "A8qg"]  # the last four exist on


def cell_name(c):
    return f"{c[0]}_{c[1]}"


def contrast(cells, c, first, second, col="coverage"):
    t = cells[c]["contrasts"]
    r = t[(t["first"] == first) & (t["second"] == second) & (t["column"] == col)]
    return r.iloc[0]


def q1(cells):
    ok, parts = True, []
    for c in cells:
        cell_ok = True
        for a, b in Q1_PAIRS:
            r = contrast(cells, c, a, b)
            inside = bool(r["ci_lo"] >= -BAND - TOL and r["ci_hi"] <= BAND + TOL)
            cell_ok &= inside
            parts.append(f"  {cell_name(c)} {a} vs {b}: {b}-{a} = {r['delta']:+.4f} CI [{r['ci_lo']:+.4f},{r['ci_hi']:+.4f}] "
                         f"{'inside' if inside else 'OUTSIDE'} +/-{BAND}")
        parts.append(f"  {cell_name(c)}: {'PASS' if cell_ok else 'FAIL'}")
        ok &= cell_ok
    return ok, parts


def delta_mean(cells, c, arm):
    ps = cells[c]["per_site"]
    d = ps[(ps["arm"] == arm) & ps["site_id"].isin(DELTA)]
    return float(d["coverage"].mean()), len(d)


def q2(cells):
    c = ("spatial", "GPP")
    if c not in cells:
        return None, ["  spatial_GPP not read"]
    r = contrast(cells, c, "A4", "A7")
    gain_ok = bool(r["ci_lo"] > 0)
    d7, n = delta_mean(cells, c, "A7")
    d4, _ = delta_mean(cells, c, "A4")
    a7 = ev.get(cells[c]["summary"], "A7", "site_weighted_coverage")
    a4 = ev.get(cells[c]["summary"], "A4", "site_weighted_coverage")
    delta_ok = d7 < 0.80
    parts = [f"  A7-A4 coverage = {r['delta']:+.4f} CI [{r['ci_lo']:+.4f},{r['ci_hi']:+.4f}] (CI above 0: {gain_ok})",
             f"  A7 site-weighted coverage {a7:.3f} (A4 {a4:.3f}); Delta towers (n={n}) mean coverage A7 {d7:.3f} "
             f"(A4 {d4:.3f}); A7 Delta < 0.80: {delta_ok}"]
    if a7 >= 0.87 and d7 >= 0.80:
        parts.append("  FALSIFIER FIRED: A7 >= 0.87 and Delta >= 0.80 -> shortfall was width shape; A7 replaces A4 as residual arm")
    return (gain_ok and delta_ok), parts


def q3(cells):
    c = ("spatial", "GPP")
    if c not in cells:
        return None, ["  spatial_GPP not read"]
    s = cells[c]["summary"]
    r = s[(s["arm"] == "A4") & (s["metric"] == "site_weighted_coverage")].iloc[0]
    ok = bool(r["ci_lo_geo"] <= 0.90 <= r["ci_hi_geo"])
    return ok, [f"  A4 spatial GPP coverage {r['estimate']:.4f}; site CI [{r['ci_lo']:.4f},{r['ci_hi']:.4f}]; "
                f"50-km cluster CI [{r['ci_lo_geo']:.4f},{r['ci_hi_geo']:.4f}] contains 0.90: {ok}"]


def q4(cells):
    bad = []
    for c, v in cells.items():
        r = v["red_line"]
        for _, x in r[r["defect"]].iterrows():
            bad.append(f"{cell_name(c)}: {x['arm']} vs {x['reference']} width={x['mean_width']:.4g} (ref {x['ref_mean_width']:.4g}) "
                       f"cov={x['coverage']:.3f} (ref {x['ref_coverage']:.3f})")
    return not bad, (["  " + b for b in bad] if bad else [f"  no DEFECT against A0 or A0w in {len(cells)} cell(s)"])


def southeast(cells):
    for tgt in ("GPP", "ET"):
        c = ("TA40", tgt)
        if c not in cells:
            continue
        ps = cells[c]["per_site"]
        ps = ps[ps["arm"].isin(READ_ARMS)]
        sites = set(ps["site_id"])
        se = [s for s in SOUTHEAST if s in sites]
        print(f"\nSOUTHEAST {cell_name(c)}: {len(se)}/{len(SOUTHEAST)} Southeast towers present; "
              f"US-ONA present: {'US-ONA' in sites}")
        groups = {"Southeast": set(se), "other (with US-ONA)": sites - set(se),
                  "other (without US-ONA)": sites - set(se) - {"US-ONA"}}
        print("  group                    n  metric   " + " ".join(f"{a:>8}" for a in READ_ARMS))
        for g, members in groups.items():
            sub = ps[ps["site_id"].isin(members)]
            for m in ("coverage", "mean_width"):
                vals = [sub[sub["arm"] == a][m].mean() for a in READ_ARMS]
                print(f"  {g:<24}{len(members):>3}  {m:<10}" + " ".join(f"{v:8.3f}" for v in vals))


def get_cov(cells, c, arm, metric="site_weighted_coverage"):
    return ev.get(cells[c]["summary"], arm, metric)


def r_checks(cells):
    """R1-R3, for each k."""
    sp, ta = ("spatial", "GPP"), ("TA40", "GPP")
    print("\nR1-R3 (2026-12-20b, A8 geographically weighted HCP)")
    for label, a8, a8q in A8_SETS:
        print(f" -- {label}: {a8} / {a8q}")
        if sp in cells:
            d4, n = delta_mean(cells, sp, "A4")
            d9, _ = delta_mean(cells, sp, "A9")
            d8, _ = delta_mean(cells, sp, a8)
            d8q, _ = delta_mean(cells, sp, a8q)
            r1 = (d8 - d4 >= 0.10 - TOL) and (d8q - d9 >= 0.05 - TOL)
            print(f"  R1 {'PASS' if r1 else 'FAIL'}: Delta-5 (n={n}) mean coverage A4 {d4:.3f} A8 {d8:.3f} (gain {d8 - d4:+.3f}, "
                  f"need >= +0.10); A9 {d9:.3f} A8q {d8q:.3f} (gain {d8q - d9:+.3f}, need >= +0.05); registered A4 0.533, A9 0.695")
        ok2, parts = True, []
        for c in cells:
            for a in (a8, a8q):
                v = get_cov(cells, c, a)
                ok2 &= (0.87 - TOL <= v <= 0.93 + TOL)
                parts.append(f"{cell_name(c)}:{a}={v:.3f}")
        p10 = []
        for c in [c for c in cells if c[0] == "spatial"]:
            for a, ref in ((a8, "A4"), (a8q, "A9")):
                v, rv = get_cov(cells, c, a, "p10_site_coverage"), get_cov(cells, c, ref, "p10_site_coverage")
                ok2 &= v >= rv - TOL
                p10.append(f"{cell_name(c)}:{a} p10={v:.3f} vs {ref} {rv:.3f}")
        print(f"  R2 {'PASS' if ok2 else 'FAIL'}: coverage in [0.87,0.93]: " + " ".join(parts))
        print("     p10 >= reference: " + " | ".join(p10))
        if ta in cells:
            ps = cells[ta]["per_site"]
            r = ps[(ps["arm"] == a8q) & (ps["site_id"] == "US-ONA")]
            if len(r):
                v = float(r["coverage"].iloc[0])
                print(f"  R3 {'PASS' if v < 0.80 else 'FAIL'}: TA40 GPP US-ONA coverage under {a8q} = {v:.3f} (need < 0.80)")
            else:
                print("  R3 NOT SCORED: US-ONA not in TA40 GPP per_site")
    for c in cells:
        man = json.loads((out_root_g / cell_name(c) / "manifest.json").read_text())
        print(f"  A8 fallback towers {cell_name(c)}: {man.get('a8_fallback_counts')}")
    for label, a8, a8q in A8_SETS:
        for c in cells:
            for a, ref in ((a8, "A4"), (a8q, "A9")):
                r = cells[c]["contrasts"]
                r = r[(r["first"] == ref) & (r["second"] == a) & (r["column"] == "coverage")] if a in ("A8", "A8q") else r.iloc[0:0]
                if len(r):
                    r = r.iloc[0]
                    print(f"  {cell_name(c)} {a}-{ref} coverage {r['delta']:+.4f} site CI [{r['ci_lo']:+.4f},{r['ci_hi']:+.4f}] "
                          f"50-km CI [{r['ci_lo_geo']:+.4f},{r['ci_hi_geo']:+.4f}]")
        break


def r4_r6(cells):
    """R4-R6 (A8u locality control, A8g no-test-mass normalisation). Printed only when the arms exist."""
    if not all("A8u" in set(v["summary"]["arm"]) for v in cells.values()):
        return
    sp = ("spatial", "GPP")
    print("\nR4-R6 (2026-12-20c, A8 controls)")
    if sp in cells:
        d = {a: delta_mean(cells, sp, a)[0] for a in ("A4", "A9", "A8", "A8q", "A8u", "A8qu", "A8g", "A8qg")}
        r4 = (d["A8"] - d["A8u"] >= 0.05 - TOL) and (d["A8q"] - d["A8qu"] >= 0.03 - TOL)
        print(f"  R4 {'PASS' if r4 else 'FAIL'}: Delta-5 mean coverage A8 {d['A8']:.3f} - A8u {d['A8u']:.3f} = "
              f"{d['A8'] - d['A8u']:+.3f} (need >= +0.05); A8q {d['A8q']:.3f} - A8qu {d['A8qu']:.3f} = "
              f"{d['A8q'] - d['A8qu']:+.3f} (need >= +0.03)")
        r5d = (d["A8g"] - d["A4"] >= 0.08 - TOL) and (d["A8qg"] - d["A9"] >= 0.04 - TOL)
    else:
        r5d = None
    ok5, parts = True, []
    for c in cells:
        for a in ("A8g", "A8qg"):
            v = get_cov(cells, c, a)
            ok5 &= (0.87 - TOL <= v <= 0.93 + TOL)
            parts.append(f"{cell_name(c)}:{a}={v:.3f}")
    r5 = ok5 and bool(r5d)
    print(f"  R5 {'PASS' if r5 else 'FAIL'}: coverage in [0.87,0.93]: " + " ".join(parts))
    if sp in cells:
        print(f"     Delta-5: A8g {d['A8g']:.3f} - A4 {d['A4']:.3f} = {d['A8g'] - d['A4']:+.3f} (need >= +0.08); "
              f"A8qg {d['A8qg']:.3f} - A9 {d['A9']:.3f} = {d['A8qg'] - d['A9']:+.3f} (need >= +0.04)")
    ok6, parts = True, []
    for c in cells:
        r = contrast(cells, c, "A9", "A8qg", col="interval_score")
        ok6 &= not (r["ci_lo"] > 0)
        parts.append(f"{cell_name(c)} {r['delta']:+.4g} [{r['ci_lo']:+.4g},{r['ci_hi']:+.4g}]")
    print(f"  R6 {'PASS' if ok6 else 'FAIL'}: interval score A8qg - A9 CI not wholly above 0: " + " | ".join(parts))
    print("  descriptive (coverage, width) for the controls:")
    for c in cells:
        for a, b in (("A8u", "A8"), ("A8qu", "A8q"), ("A4", "A8g"), ("A9", "A8qg")):
            r = contrast(cells, c, a, b)
            w = contrast(cells, c, a, b, col="mean_width")
            print(f"   {cell_name(c)} {b}-{a} coverage {r['delta']:+.4f} [{r['ci_lo']:+.4f},{r['ci_hi']:+.4f}] "
                  f"width {w['delta']:+.4g} [{w['ci_lo']:+.4g},{w['ci_hi']:+.4g}]")


def repro_check(cells):
    """every arm and metric shared with FC_REPRO_ROOT (stage 03b) must match to 1e-9, else stop."""
    rr = os.environ.get("FC_REPRO_ROOT")
    if not rr:
        return
    worst = 0.0
    for c, v in cells.items():
        old = pd.read_csv(Path(rr) / cell_name(c) / "summary.csv")
        m = v["summary"].merge(old, on=["arm", "metric"], suffixes=("", "_old"))
        for col in ("estimate", "ci_lo", "ci_hi", "ci_lo_geo", "ci_hi_geo"):
            diff = (m[col] - m[col + "_old"]).abs().max(skipna=True)
            worst = max(worst, 0.0 if pd.isna(diff) else float(diff))
        n_old = old.groupby("arm").ngroups
        print(f"REPRO {cell_name(c)}: {m['arm'].nunique()} of {n_old} stage-03b arms matched on (arm, metric)")
    print(f"REPRO max abs diff vs {rr}: {worst:.2e} -> {'PASS' if worst <= 1e-9 else 'FAIL'}")
    if worst > 1e-9:
        sys.exit("REPRO FAIL: stop")


out_root_g = None


def main():
    global out_root_g
    allow = os.environ.get("FC_ALLOW_DRY", "0") == "1"
    root = Path(os.environ.get("FC_ROOT", "."))
    out_root = Path(os.environ.get("FC_OUT_ROOT", str(root / ("runs/stage03b_dry" if allow else "runs/stage03b"))))
    out_root_g = out_root
    print(f"== stage 03b read == out_root={out_root} allow_dry={allow}")
    cells = {}
    for c in ev.CELLS:
        d = out_root / cell_name(c)
        mp = d / "manifest.json"
        if not mp.exists():
            sys.exit(f"MISSING {mp}")
        man = json.loads(mp.read_text())
        if (man.get("dry") or man.get("fake_quantile_models")) and not allow:
            sys.exit(f"REFUSE: {mp} has dry={man.get('dry')} fake_quantile_models={man.get('fake_quantile_models')}; "
                     "set FC_ALLOW_DRY=1 to read it")
        ka = {k: "%.1e" % v["abs_diff"] for k, v in man.get("known_answer", {}).items()}
        mt_ = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime((d / "summary.csv").stat().st_mtime))
        print(f"PROVENANCE {cell_name(c)} dir={d} summary_mtime={mt_} input_preds_md5={man.get('input_preds_md5')} "
              f"n_clusters={man.get('n_clusters_50km')} n_test_sites={man.get('n_test_sites')} dry={man.get('dry')} "
              f"finished={man.get('finished_utc')} known_answer_absdiff={ka}")
        cells[c] = {"summary": pd.read_csv(d / "summary.csv"), "contrasts": pd.read_csv(d / "contrasts.csv"),
                    "per_site": pd.read_csv(d / "per_site.csv"), "red_line": pd.read_csv(d / "red_line.csv")}

    repro_check(cells)
    print("\ncell arm cov_site [site CI] [50km CI] cov_p10 width rel_width")
    for c, v in cells.items():
        for a in ALL_ARMS:
            s = v["summary"]
            r = s[(s["arm"] == a) & (s["metric"] == "site_weighted_coverage")]
            if not len(r):
                continue
            r = r.iloc[0]
            print(f"{cell_name(c):<12}{a:<4} {r['estimate']:.3f} [{r['ci_lo']:.3f},{r['ci_hi']:.3f}] "
                  f"[{r['ci_lo_geo']:.3f},{r['ci_hi_geo']:.3f}] p10={ev.get(s, a, 'p10_site_coverage'):.3f} "
                  f"w={ev.get(s, a, 'mean_width'):.4g} rw={ev.get(s, a, 'mean_rel_width'):.4g}")

    print()
    for name, fn, rule in (
            ("Q1", q1, "AMENDMENT 2: paired site-bootstrap CI of coverage B-S (full-fit vs fold-fit test predictor, same fold-k threshold) inside [-0.03,+0.03] for S4/B4 and S9/B9 in every cell"),
            ("Q2", q2, "spatial GPP: A7 gain over A4 has CI above 0 AND Delta-tower mean coverage under A7 < 0.80"),
            ("Q3", q3, "spatial GPP: A4 coverage 50-km cluster CI contains 0.90"),
            ("Q4", q4, "no arm in any cell is a DEFECT against A0 or A0w")):
        ok, lines = fn(cells)
        print(f"{name} {'NOT SCORED' if ok is None else ('PASS' if ok else 'FAIL')} -- {rule}")
        for ln in lines:
            print(ln)
    if not q1(cells)[0]:
        print("Q1 DECISION (AMENDMENTS 1-2): failed in at least one cell -> the full-fit predictor changes coverage at matched "
              "calibration; the S arms (HCP, they carry the theorem) become the primary construction; stage-03 and C arms are sensitivities")
    else:
        print("Q1 DECISION (AMENDMENTS 1-2): holds in all cells -> the full-fit predictor does not move coverage at matched "
              "calibration; stage-03 construction stays primary; S arms are its validity check")
    print("DESCRIPTIVE (not scored): A vs S/C/B differ in calibration size as well; expected S-over-A from size alone ~ +0.05")
    for c in cells:
        for a, b in DESCRIPTIVE_PAIRS:
            r = contrast(cells, c, a, b)
            print(f"  {cell_name(c)} {b}-{a} = {r['delta']:+.4f} CI [{r['ci_lo']:+.4f},{r['ci_hi']:+.4f}] 50-km [{r['ci_lo_geo']:+.4f},{r['ci_hi_geo']:+.4f}]")
    print("GUARANTEE RULE: any statement of a guarantee in this project cites the S arms only (C4/C9 have no theorem)")

    c = ("spatial", "GPP")
    if c in cells:
        print("\nDELTA towers (spatial GPP) mean per-site coverage:")
        for a in ("A4", "A7"):
            m, n = delta_mean(cells, c, a)
            print(f"  {a}: {m:.3f} (n={n})")
    southeast(cells)
    r_checks(cells)
    r4_r6(cells)


if __name__ == "__main__":
    main()
