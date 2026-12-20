"""descriptive per-site coverage/width for Florida (US-SP1, US-xDS) and the 11 US Southeast TA40 test towers,
from stage-03 per_site.csv. No new fitting. Writes runs/stage03/regional_TA40_<target>.csv."""
import sys
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from fluxcp.evaluate import FLORIDA, SOUTHEAST  # noqa: E402
sites = pd.read_csv(ROOT / "data/daily/sites.csv").set_index("site_id")
for tgt in ["GPP", "ET"]:
    p = pd.read_csv(ROOT / f"runs/stage03/TA40_{tgt}/per_site.csv")
    se = p[p.site_id.isin(SOUTHEAST)]
    assert se.site_id.nunique() == len(SOUTHEAST), "missing Southeast sites"
    cov = se.pivot(index="site_id", columns="arm", values="coverage")
    cov.insert(0, "igbp", sites.loc[cov.index, "igbp"]); cov.insert(1, "florida", cov.index.isin(FLORIDA))
    arms = ["A0", "A1", "A2", "A3", "A4", "A5", "A6", "A9"]
    cov_only = cov.copy()
    # 2026-12-20a: width (mean interval width) and rel_width (width / mean |y|) beside the coverage columns
    for col, suf in (("mean_width", "_width"), ("rel_width", "_rel_width")):
        extra = se.pivot(index="site_id", columns="arm", values=col)[arms].add_suffix(suf)
        cov = cov.join(extra)
    wcols = [c for c in cov.columns if c.endswith("width")]
    cov.round({c: 5 for c in wcols}).round({c: 3 for c in arms}).to_csv(ROOT / f"runs/stage03/regional_TA40_{tgt}.csv")
    allsites = p.pivot(index="site_id", columns="arm", values="coverage")[arms]
    print(f"== TA40 {tgt}: Southeast towers (n={len(cov)}) per-site coverage")
    print(cov_only.round(2).to_string())
    print("mean Southeast:", cov[arms].mean().round(3).to_dict())
    print("mean other TA40:", allsites.drop(index=SOUTHEAST).mean().round(3).to_dict())
    print("mean Southeast width:", cov[[a + "_width" for a in arms]].mean().round(4).to_dict())
    wid = p.pivot(index="site_id", columns="arm", values="mean_width")[arms]
    print("mean other TA40 width:", wid.drop(index=SOUTHEAST).mean().round(4).to_dict())
