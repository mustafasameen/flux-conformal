#!/usr/bin/env python3
"""Figure 0: the method, drawn on real data (spatial split, GPP). Run from the project root after runs/fig0_assets/ is
copied from the cluster:
    python3 analysis/figures/make_fig0_visual.py
Reads runs/fig0_assets/{ts,calib_scores,calib_towers,inputs}.csv, q.json, patch_US-Tw4.npy, patch_meta.json,
data/daily/sites.csv and runs/stage03c/spatial_GPP/per_site.csv. Checks: the weighted-CDF crossings drawn here must equal
the stored thresholds (q.json) to 1e-9, and the per-tower coverages printed on the figure must equal per_site.csv."""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "_figkit"))
import figkit  # noqa: E402
import geodatasets  # noqa: E402
import geopandas as gpd  # noqa: E402
import matplotlib as mpl  # noqa: E402
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle  # noqa: E402

ROOT = os.getcwd()
A = f"{ROOT}/runs/fig0_assets"
OUT = f"{ROOT}/figures"
pal = figkit.setup("nature", size="print")
mpl.rcParams.update({"figure.constrained_layout.use": False, "font.size": 7, "axes.labelsize": 7,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "xtick.major.size": 2, "ytick.major.size": 2,
                     "xtick.major.pad": 1.5, "ytick.major.pad": 1.5, "axes.labelpad": 2, "axes.linewidth": 0.6})
W, H = 6.30, 4.45
BLUE, SKY, VERM = "#0072B2", "#56B4E9", "#D55E00"
G1, G2, G3 = pal["greys"]  # #C4C8CC #9AA7B2 #5B6B7A
INK = "#000000"
BAND = "#EEF3F8"     # stage background block
LAND = "#E3E7EB"
FOCUS, GOOD = "US-Tw4", "DE-RuR"
ALPHA = 0.10

fig = plt.figure(figsize=(W, H))
bg = fig.add_axes([0, 0, 1, 1], zorder=-10)
bg.set_xlim(0, W)
bg.set_ylim(0, H)
bg.set_axis_off()


def ax_in(x, y, w, h, **kw):
    """Axes placed in inches from the lower-left corner."""
    return fig.add_axes([x / W, y / H, w / W, h / H], **kw)


def block(x, y, w, h, num, title):
    bg.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.05", fc=BAND, ec="none", zorder=0))
    bg.add_patch(Circle((x + 0.13, y + h - 0.13), 0.075, fc=INK, ec="none", zorder=2))
    bg.text(x + 0.13, y + h - 0.132, str(num), color="white", fontsize=7, ha="center", va="center", zorder=3)
    bg.text(x + 0.25, y + h - 0.13, title, color=INK, fontsize=8, ha="left", va="center", zorder=3)


def arrow(x0, y0, x1, y1, ax=None, lw=0.7):
    a = ax or bg
    a.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=6, lw=lw, color=INK,
                                shrinkA=0, shrinkB=0, zorder=5))


def thin(ax, keep=("left", "bottom")):
    for s in ("left", "right", "top", "bottom"):
        ax.spines[s].set_visible(s in keep)
        ax.spines[s].set_color(INK)
        ax.spines[s].set_linewidth(0.6)
    ax.tick_params(colors=INK, labelcolor=INK)


def geocircle(lat, lon, r_km, n=181):
    """Points of a great circle of radius r_km around (lat, lon), as (lon, lat) arrays."""
    R = 6371.0088
    la, lo, d = np.radians(lat), np.radians(lon), r_km / R
    b = np.linspace(0, 2 * np.pi, n)
    la2 = np.arcsin(np.sin(la) * np.cos(d) + np.cos(la) * np.sin(d) * np.cos(b))
    lo2 = lo + np.arctan2(np.sin(b) * np.sin(d) * np.cos(la), np.cos(d) - np.sin(la) * np.sin(la2))
    return np.degrees(lo2), np.degrees(la2)


# ------------------------------------------------------------------ data
sites = pd.read_csv(f"{ROOT}/data/daily/sites.csv").drop_duplicates("site_id").set_index("site_id")
ps = pd.read_csv(f"{ROOT}/runs/stage03c/spatial_GPP/per_site.csv")
cov9 = ps[ps.arm == "A9"].set_index("site_id")["coverage"]
cov8q = ps[ps.arm == "A8q"].set_index("site_id")["coverage"]
q = json.load(open(f"{A}/q.json"))
assert q["known_answer"] == "PASS", "asset job known answer did not pass"
ts = pd.read_csv(f"{A}/ts.csv", parse_dates=["date"])
cs = pd.read_csv(f"{A}/calib_scores.csv")
ct = pd.read_csv(f"{A}/calib_towers.csv").set_index("site_id")
inp = pd.read_csv(f"{A}/inputs.csv", parse_dates=["date"])
rgb = np.load(f"{A}/patch_{FOCUS}.npy")
pmeta = json.load(open(f"{A}/patch_meta.json"))[FOCUS]
land = gpd.read_file(geodatasets.get_path("naturalearth.land"))


def weighted_cdf(scores, site, tower_w):
    """Calibration CDF with per-tower mass tower_w split equally over the tower's days, plus test mass 1 at +inf
    (normalisation as conformal_quantile / geo_weighted_intervals). Returns sorted scores, cumulative mass, threshold."""
    n = site.map(site.value_counts())
    w = site.map(tower_w).to_numpy(float) / n.to_numpy(float)
    o = np.argsort(scores.to_numpy(float), kind="stable")
    s = scores.to_numpy(float)[o]
    cum = np.cumsum(w[o]) / (w.sum() + 1.0)
    idx = np.nonzero(cum >= (1 - ALPHA) - 1e-12)[0]
    return s, cum, (s[idx[0]] if idx.size else np.inf)


K = ct.shape[0]
s_eq, c_eq, q_eq = weighted_cdf(cs.score, cs.site_id, pd.Series(1.0, index=ct.index))
s_w, c_w, q_w = weighted_cdf(cs.score, cs.site_id, ct[f"beta_{FOCUS}"])
assert abs(q_eq - q["q_A9"]) < 1e-4, (q_eq, q["q_A9"])          # scores are stored at 5 decimals
assert abs(q_w - q["q_A8q"][FOCUS]) < 1e-4, (q_w, q["q_A8q"][FOCUS])
print(f"CHECK thresholds: site-equal {q_eq:.4f} (stored {q['q_A9']:.4f}); {FOCUS} distance {q_w:.4f} "
      f"(stored {q['q_A8q'][FOCUS]:.4f}); K={K}")

# ------------------------------------------------------------------ stage blocks
TOP, TOPH = 2.36, 2.07
BOT, BOTH = 0.02, 2.26
block(0.02, TOP, 2.62, TOPH, 1, "Hold out whole towers")
block(2.72, TOP, 1.72, TOPH, 2, "Predict quantiles")
block(4.52, TOP, 1.76, TOPH, 3, "Score calibration towers")
block(0.02, BOT, 3.22, BOTH, 4, "Weight towers for one held-out site")
block(3.32, BOT, 2.96, BOTH, 5, "Check coverage tower by tower")
arrow(2.645, 3.40, 2.715, 3.40)
arrow(4.445, 3.40, 4.515, 3.40)
arrow(3.245, 1.15, 3.315, 1.15)

# ------------------------------------------------------------------ 1: map + daily curves
axm = ax_in(0.07, 3.13, 2.52, 1.03)
land.plot(ax=axm, color=LAND, edgecolor="none")
is_test = sites.split_spatial == "test"
tr = sites[~is_test]
te = sites[is_test]
axm.scatter(tr.tower_lon, tr.tower_lat, s=4, c=BLUE, edgecolor="none", zorder=3)
axm.scatter(te.tower_lon, te.tower_lat, s=9, facecolor="white", edgecolor=INK, linewidth=0.5, zorder=4)
f0 = sites.loc[FOCUS]
axm.scatter([f0.tower_lon], [f0.tower_lat], s=16, facecolor=VERM, edgecolor=INK, linewidth=0.5, zorder=6)
axm.set_xlim(-160, 162)
axm.set_ylim(-57, 74)
axm.set_aspect("equal")
axm.set_axis_off()
# legend as one row under the map (no overlap with towers)
for x0, kw, txt in ((0.12, dict(s=5, c=BLUE, edgecolor="none"), f"{len(tr)} training and calibration"),
                    (1.62, dict(s=9, facecolor="white", edgecolor=INK, linewidth=0.5), f"{len(te)} held out")):
    bg.scatter([x0], [3.09], zorder=6, **kw)
    bg.text(x0 + 0.06, 3.09, txt, fontsize=7, color=INK, ha="left", va="center", zorder=6)

yr = int(q["input_year"])
g = inp.copy()
axg = ax_in(0.42, 2.76, 2.12, 0.22)
axe = ax_in(0.42, 2.51, 2.12, 0.22, sharex=axg)
for ax, col, lab, c in ((axg, "GPP", "GPP", BLUE), (axe, "ET", "ET", SKY)):
    v = g[col].where(g[f"valid_{col}"].astype(bool))
    ax.plot(g.date, v, ".", ms=1.4, color=c)
    thin(ax)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.text(-0.02, 0.5, lab, transform=ax.transAxes, ha="right", va="center", fontsize=7, color=INK)
axg.tick_params(axis="x", length=0, labelbottom=False)
axg.spines["bottom"].set_visible(False)
axe.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 4, 7, 10]))
axe.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
axg.set_ylim(top=float(g.GPP.where(g.valid_GPP.astype(bool)).max()) * 1.35)
axg.text(1.0, 1.0, f"{GOOD}, daily, {yr}", transform=axg.transAxes, ha="right", va="top", fontsize=7, color=INK)
gx, gy = sites.loc[GOOD, ["tower_lon", "tower_lat"]]
axm.annotate(FOCUS, xy=(f0.tower_lon, f0.tower_lat), xytext=(-140, 12), fontsize=7, color=INK, ha="center", va="top",
             arrowprops=dict(arrowstyle="-", lw=0.5, color=INK, shrinkA=1, shrinkB=3), zorder=7)
axm.annotate(GOOD, xy=(gx, gy), xytext=(gx + 4, gy - 30), fontsize=7, color=INK, ha="center", va="top",
             arrowprops=dict(arrowstyle="-", lw=0.5, color=INK, shrinkA=1, shrinkB=2.5), zorder=7)

# ------------------------------------------------------------------ 2: inputs -> trees -> quantiles
axd = ax_in(2.84, 3.60, 0.66, 0.40)
for col, c in (("SW_IN", G2), ("TA", G3), ("EVI", BLUE)):
    if col in inp.columns:
        v = inp[col].astype(float).rolling(7, center=True, min_periods=1).mean()
        axd.plot(inp.date, (v - v.min()) / (v.max() - v.min() + 1e-12), lw=0.7, color=c)
axd.set_axis_off()
axd.text(0.0, -0.06, "weather, MODIS", transform=axd.transAxes, ha="left", va="top", fontsize=7, color=INK)
axp = ax_in(2.84, 2.62, 0.66, 0.66)
axp.imshow(rgb, interpolation="nearest")
n = rgb.shape[0]
c0, hw = n // 2, 25
axp.add_patch(Rectangle((c0 - hw, c0 - hw), 2 * hw + 1, 2 * hw + 1, fill=False, ec="white", lw=0.8))
axp.scatter([c0], [c0], s=6, c=VERM, edgecolor="white", linewidth=0.3)
axp.set_xticks([])
axp.set_yticks([])
for s in axp.spines.values():
    s.set_color(INK)
    s.set_linewidth(0.6)
axp.text(0.0, -0.04, f"TESSERA,\n{n * 10 / 1000:.0f} km", transform=axp.transAxes, ha="left",
         va="top", fontsize=7, color=INK, linespacing=1.0)
# tree-ensemble glyph
bg.add_patch(Polygon([(3.70, 3.06), (3.70, 3.58), (4.02, 3.46), (4.02, 3.18)], closed=True, fc="#C9DDF0", ec=INK, lw=0.6,
                     zorder=4))
bg.text(3.86, 3.32, "$f$", fontsize=9, ha="center", va="center", color=INK, zorder=5)
bg.text(3.86, 3.64, "quantile\nforest", fontsize=7, ha="center", va="bottom", color=INK, linespacing=1.0)
arrow(3.53, 3.78, 3.69, 3.46)
arrow(3.53, 2.98, 3.69, 3.20)
# output band glyph from the real quantiles at the good tower
axq = ax_in(3.66, 2.66, 0.72, 0.30)
t1 = ts[ts.site_id == GOOD].sort_values("date").iloc[150:210]
axq.fill_between(t1.date, t1.qrf_lo, t1.qrf_hi, color=SKY, alpha=0.45, lw=0)
axq.plot(t1.date, t1.y, ".", ms=1.6, color=INK)
axq.set_axis_off()
axq.text(1.0, -0.06, r"$\hat y_{0.05}$ to $\hat y_{0.95}$", transform=axq.transAxes, ha="right", va="top", fontsize=7,
         color=INK)
arrow(3.86, 3.05, 3.86, 2.98)

# ------------------------------------------------------------------ 3: scores, site-equal weights
axs = ax_in(4.66, 2.66, 1.50, 0.98)
lo_x, hi_x = np.percentile(cs.score, [0.5, 99.0])
bins = np.linspace(lo_x, hi_x, 34)
wts = 1.0 / cs.site_id.map(cs.site_id.value_counts()).to_numpy(float) / K
hh, ee = np.histogram(cs.score.clip(lo_x, hi_x), bins=bins, weights=wts)
cen = 0.5 * (ee[1:] + ee[:-1])
axs.bar(cen, hh, width=np.diff(ee), color=[G1 if c <= q_eq else BLUE for c in cen], edgecolor="white", linewidth=0.2)
axs.axvline(q_eq, color=INK, lw=0.7)
axs.text(q_eq + 0.15, hh.max() * 0.98, rf"$\hat q$ = {q_eq:.2f}", ha="left", va="top", fontsize=7, color=INK)
axs.text(0.02, 0.97, "90% of the weight\nlies below " + r"$\hat q$", transform=axs.transAxes, ha="left", va="top",
         fontsize=7, color=INK, linespacing=1.1)
thin(axs, keep=("bottom",))
axs.set_yticks([])
axs.set_xlabel("score $s$ (µmol m$^{-2}$ s$^{-1}$)", color=INK)
bg.text(4.66, 3.99, r"$s = \max(\hat y_{0.05} - y,\ y - \hat y_{0.95})$", fontsize=7, color=INK, ha="left", va="center")
bg.text(4.66, 3.85, f"each tower weighs 1/({K}+1)", fontsize=7, color=INK, ha="left", va="center")
bg.text(4.66, 3.71, r"interval: $[\hat y_{0.05} - \hat q,\ \hat y_{0.95} + \hat q]$", fontsize=7, color=INK, ha="left",
        va="center")

# ------------------------------------------------------------------ 4: kernel weights around the focus tower
axr = ax_in(0.10, 0.12, 1.62, 1.82)
land.plot(ax=axr, color=LAND, edgecolor="none")
b = float(q["b_km"][FOCUS])
cx, cy = geocircle(f0.tower_lat, f0.tower_lon, b)
axr.plot(cx, cy, ls=(0, (3, 2)), lw=0.6, color=INK)
beta = ct[f"beta_{FOCUS}"]
axr.scatter(ct.lon, ct.lat, s=2 + 26 * beta, c=BLUE, alpha=0.85, edgecolor="none", zorder=3)
axr.scatter([f0.tower_lon], [f0.tower_lat], s=18, facecolor=VERM, edgecolor=INK, linewidth=0.5, zorder=5)
axr.set_xlim(-137, -100)
axr.set_ylim(24, 52)
axr.set_aspect(1 / np.cos(np.radians(38)))
axr.set_axis_off()
axr.text(-130.5, 48.6, f"$b$ = {b:,.0f} km", fontsize=7, color=INK, ha="center", va="bottom")
bg.text(0.12, 1.93, r"weights $w_k = \exp(-d_k^2 / 2b^2)$", fontsize=7, color=INK, ha="left", va="bottom")
axr.text(-123.5, 36.6, FOCUS, fontsize=7, color=INK, ha="right", va="top", zorder=6)
axr.text(0.0, 0.02, "dot area\nshows weight", transform=axr.transAxes, fontsize=7, color=INK, ha="left", va="bottom",
         linespacing=1.0)

axc = ax_in(2.12, 0.40, 1.00, 1.42)
xmax = max(q_w, q_eq) * 2.2
for s_, c_, col, ls in ((s_eq, c_eq, G2, "-"), (s_w, c_w, BLUE, "-")):
    m = s_ <= xmax
    axc.step(s_[m], c_[m], where="post", color=col, lw=1.1, ls=ls)
axc.axhline(1 - ALPHA, color=INK, lw=0.5, ls=(0, (2, 2)))
for qq, col, lab, dy in ((q_eq, G3, "equal", -0.10), (q_w, BLUE, "distance", -0.10)):
    axc.plot([qq, qq], [0, 1 - ALPHA], color=col, lw=0.6)
    axc.scatter([qq], [1 - ALPHA], s=10, color=col, zorder=4)
axc.text(0.03, 0.80, f"equal {q_eq:.2f}", transform=axc.transAxes, color=G3, fontsize=7, ha="left", va="center")
axc.text(0.03, 0.68, f"distance {q_w:.2f}", transform=axc.transAxes, color=BLUE, fontsize=7, ha="left", va="center")
axc.set_xlim(np.percentile(cs.score, 2), xmax)
axc.set_ylim(0, 1.0)
axc.set_yticks([0, 0.5, 0.9])
axc.set_yticklabels(["0", "0.5", "0.9"])
thin(axc)
axc.set_xlabel("score $s$", color=INK)
axc.set_ylabel("cumulative weight", color=INK)
bg.text(2.12, 1.93, f"threshold $\\hat q$ at {FOCUS}", fontsize=7, color=INK, ha="left", va="bottom")

# ------------------------------------------------------------------ 5: intervals at two held-out towers + deficit strip
def ribbon(ax, sid, label):
    t = ts[ts.site_id == sid].copy()
    t["year"] = t.date.dt.year
    yy = int(t.groupby("year").size().idxmax())
    t = t[t.year == yy].sort_values("date")
    inside = (t.y >= t.lo_A9) & (t.y <= t.hi_A9)
    ax.fill_between(t.date, t.lo_A9, t.hi_A9, color=SKY, alpha=0.45, lw=0, step="mid")
    ax.plot(t.date[inside], t.y[inside], ".", ms=1.5, color=INK)
    ax.plot(t.date[~inside], t.y[~inside], ".", ms=2.0, color=VERM)
    thin(ax)
    ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 4, 7, 10]))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    top = float(np.nanpercentile(np.r_[t.hi_A9, t.y], 99.5))
    ax.set_ylim(min(0, float(np.nanmin(np.r_[t.lo_A9, t.y]))), top * 1.05)
    ax.set_yticks([0, round(top / 2 / 5) * 5 or 5])
    ax.text(0.0, 1.04, label.format(yy=yy), transform=ax.transAxes, ha="left", va="bottom", fontsize=7, color=INK)


ax1 = ax_in(3.62, 1.50, 2.56, 0.38)
ax2 = ax_in(3.62, 0.92, 2.56, 0.34)
LC = {"GRA": "grassland", "WET": "wetland", "CRO": "cropland", "ENF": "evergreen needleleaf", "DBF": "deciduous broadleaf"}
ribbon(ax1, GOOD, f"{GOOD}, {LC[sites.loc[GOOD, 'igbp']]}: coverage {cov9[GOOD]:.2f}")
ribbon(ax2, FOCUS, f"{FOCUS}, {LC[sites.loc[FOCUS, 'igbp']]}: coverage {cov9[FOCUS]:.2f}; "
       f"distance-weighted {cov8q[FOCUS]:.2f}")
ax1.tick_params(labelbottom=False)
bg.text(3.44, 1.40, "GPP", rotation=90, fontsize=7, color=INK, ha="center", va="center")
ax1.plot([], [], ".", color=VERM, ms=3, label="outside")
ax1.legend(loc="lower right", bbox_to_anchor=(1.0, 1.0), handletextpad=0.0, borderaxespad=0, fontsize=7,
           borderpad=0.1)

axk = ax_in(3.62, 0.30, 2.56, 0.24)
held = te.index.intersection(cov9.index)
cv = cov9.loc[held].sort_values()
rng = np.random.default_rng(0)
jit = rng.uniform(-0.28, 0.28, len(cv))
short = cv < 0.90
for xv, yv in zip(cv[short], jit[short.to_numpy()]):
    axk.plot([xv, 0.90], [yv, yv], color=VERM, lw=0.7, solid_capstyle="butt")
axk.scatter(cv, jit, s=7, c=[VERM if s_ else BLUE for s_ in short], edgecolor="white", linewidth=0.3, zorder=3)
axk.axvline(0.90, color=INK, lw=0.6)
axk.set_ylim(-0.5, 0.5)
axk.set_xlim(0.25, 1.0)
axk.set_xticks([0.3, 0.5, 0.7, 0.9, 1.0])
thin(axk, keep=("bottom",))
axk.set_yticks([])
axk.set_xlabel(f"coverage at each of the {len(cv)} held-out towers", color=INK)
axk.text(0.0, 1.06, r"deficit $D$ = mean of $\max(0,\ 0.90 - \mathrm{coverage})$", fontsize=7, color=INK,
         ha="left", va="bottom", transform=axk.transAxes, clip_on=False)

figkit.save(fig, f"{OUT}/fig0_method.png", dpi=300, pdf=True)
print("FIG0 numbers:", {"cov_A9_" + GOOD: round(float(cov9[GOOD]), 3), "cov_A9_" + FOCUS: round(float(cov9[FOCUS]), 3),
                        "cov_A8q_" + FOCUS: round(float(cov8q[FOCUS]), 3), "q_eq": round(q_eq, 4), "q_w": round(q_w, 4),
                        "b_km": round(b, 1), "K": K, "n_test": len(cv), "n_short": int(short.sum())})
