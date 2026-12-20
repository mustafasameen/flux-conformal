"""Stage 03 reader: prints the cell table and P1-P5 + red line exactly as scored.
FC_READ_SCENARIO=spatial scores spatial cells only and never opens TA40 paths."""
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import pandas as pd  # noqa: E402

from fluxcp import evaluate as ev  # noqa: E402


def main():
    allow = os.environ.get("FC_ALLOW_DRY", "0") == "1"
    root = Path(os.environ.get("FC_ROOT", "."))
    out_root = Path(os.environ.get("FC_OUT_ROOT", str(root / ("runs/stage03_dry" if allow else "runs/stage03"))))
    scen = os.environ.get("FC_READ_SCENARIO", "all")
    wanted = [c for c in ev.CELLS if scen == "all" or c[0] == scen]
    if not wanted:
        sys.exit(f"FC_READ_SCENARIO={scen!r}: use 'spatial', 'TA40' or 'all'")

    print(f"== stage 03 read == out_root={out_root} scenario={scen} allow_dry={allow}")
    cells = {}
    for c in wanted:
        d = out_root / f"{c[0]}_{c[1]}"
        mp = d / "manifest.json"
        if not mp.exists():
            sys.exit(f"MISSING {mp}")
        man = json.loads(mp.read_text())
        if (man.get("dry") or man.get("fake_quantile_models")) and not allow:
            sys.exit(f"REFUSE: {mp} has dry={man.get('dry')} fake_quantile_models={man.get('fake_quantile_models')}; "
                     "set FC_ALLOW_DRY=1 to read it")
        print(f"PROVENANCE {c[0]}_{c[1]} dir={d} summary_mtime="
              f"{time.strftime('%Y-%m-%d %H:%M:%S', time.localtime((d / 'summary.csv').stat().st_mtime))} "
              f"contrasts_mtime={time.strftime('%Y-%m-%d %H:%M:%S', time.localtime((d / 'contrasts.csv').stat().st_mtime))} "
              f"input_preds_sha256={man.get('input_preds_sha256')} dry={man.get('dry')} fake={man.get('fake_quantile_models')} "
              f"finished={man.get('finished_utc')}")
        cells[c] = {"summary": pd.read_csv(d / "summary.csv"), "contrasts": pd.read_csv(d / "contrasts.csv")}

    print("\ncell arm cov_site cov_p10 share<0.80 width rel_width cov_day")
    for c, v in cells.items():
        for a in ev.ARMS:
            g = lambda m: ev.get(v["summary"], a, m)  # noqa: E731
            print(f"{c[0]}_{c[1]:<4} {a} {g('site_weighted_coverage'):.3f} {g('p10_site_coverage'):.3f} "
                  f"{g('share_sites_below'):.3f} {g('mean_width'):.4g} {g('mean_rel_width'):.4g} "
                  f"{g('day_pooled_coverage'):.3f}")

    print()
    for name, fn in (("P1", ev.score_p1), ("P2", ev.score_p2), ("P3", ev.score_p3), ("P4", ev.score_p4),
                     ("P5", ev.score_p5)):
        ok, detail = fn(cells)
        verdict = "NOT SCORED" if ok is None else ("HOLDS" if ok else "FAILS")
        print(f"{name} {verdict} -- {detail}")
    defects = []
    for c, v in cells.items():
        for a, w, cov in ev.red_line(v["summary"]):
            defects.append(f"{c[0]}_{c[1]}:{a} width={w:.4g} cov={cov:.3f}")
    print("RED_LINE " + ("DEFECT -- " + "; ".join(defects) if defects else
                         f"OK -- no arm has width >= A0 and coverage <= A0 in {len(cells)} cell(s)"))
    if scen != "all":
        print(f"NOTE: only {scen} cells read; P2/P5 cover those cells only, P3 needs both scenarios.")


if __name__ == "__main__":
    main()
