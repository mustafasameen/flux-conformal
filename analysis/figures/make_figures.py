#!/usr/bin/env python3
"""Four data figures for the flux-tower conformal project. Run from the project root:
    python3 analysis/figures/make_figures.py
Every plotted value is read from data/daily/sites.csv, runs/stage03c/<cell>/{per_site,summary}.csv (fig1-3)
and runs/stage03d/<cell>/{per_site,summary,contrasts}.csv (fig4). fig5 reads runs/fig5_scene/ (TESSERA scene, job
fc_fig5scene), runs/stage03/spatial_GPP, runs/stage04f/<cell>/ and the stage-04e job log. fig6 reads runs/stage03f_B/<cell>/<rule>/{perm.csv,summary.json}. fig7 reads runs/stage05c_cb_test/GPP/
{per_tower.csv,primary.json} and runs/stage03f_A/<cell>/rules.csv. fig8 reads runs/stage06/<cell>/{a0_floor,a2_blocks_towers,
a2_persistence,a2b_prediction}.csv."""
import json
import os
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "_figkit"))
import figkit  # noqa: E402
import geodatasets  # noqa: E402
import geopandas as gpd  # noqa: E402
import matplotlib as mpl  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.patheffects  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

ROOT = os.getcwd()
OUT = os.path.join(ROOT, "figures")
pal = figkit.setup("nature", size="print")
mpl.rcParams.update({"axes.titlesize": 8, "legend.fontsize": 7, "axes.labelsize": 8})  # sizes used: 7, 8, 10

W = 6.30
BLUE, ORANGE, GREEN, PURPLE, VERM = "#0072B2", "#E69F00", "#009E73", "#56B4E9", "#D55E00"
G1, G2, G3 = pal["greys"]  # #C4C8CC #9AA7B2 #5B6B7A
REF = "#9AA7B2"
CELLS = ["spatial_GPP", "spatial_ET", "TA40_GPP", "TA40_ET"]
CELL_NAME = {"spatial_GPP": "Spatial split, GPP", "spatial_ET": "Spatial split, ET",
             "TA40_GPP": "TA40 split, GPP", "TA40_ET": "TA40 split, ET"}
# internal code -> (plain name, colour, linestyle, marker)
ARMS = {
    "A0": ("Climatology band", G1, "-", "s"),
    "A1": ("Raw QRF quantiles", G2, (0, (4, 2)), "^"),
    "A4": ("Conformal residual", ORANGE, "-", "D"),
    "A9": ("Conformal QRF (CQR)", BLUE, "-", "o"),
    "S9": ("Split CQR (HCP)", GREEN, (0, (1, 1.5)), "v"),
    "A8q": ("Distance-weighted CQR", PURPLE, "-", "P"),
}
FOCAL = "A9"
DELTA = ["US-Sne", "US-Snf", "US-Tw1", "US-Tw3", "US-Tw4"]


def per_site(cell):
    return pd.read_csv(f"{ROOT}/runs/stage03c/{cell}/per_site.csv")


def summary(cell):
    return pd.read_csv(f"{ROOT}/runs/stage03c/{cell}/summary.csv")


sites = pd.read_csv(f"{ROOT}/data/daily/sites.csv").set_index("site_id")


def ref_label(ax, x, y, tr=None):
    ax.text(x, y, "nominal 0.90", color="#000000", fontsize=7, ha="right", va="bottom",
            transform=tr or ax.get_xaxis_transform(), clip_on=False)


# ---------------------------------------------------------------- fig 1
def fig1():
    land = gpd.read_file(geodatasets.get_path("naturalearth.land"))
    cmap = LinearSegmentedColormap.from_list("bl", plt.get_cmap("Blues")(np.linspace(0.18, 1.0, 256)))
    norm = mpl.colors.Normalize(0, 1)
    ps = per_site("spatial_GPP"), per_site("TA40_GPP")
    fig, axes = plt.subplots(2, 1, figsize=(W, 5.0))
    for ax, split, p, letter in zip(axes, ["spatial", "TA40"], ps, "ab"):
        land.plot(ax=ax, color="#EEF0F2", edgecolor="none")
        t = p[p.arm == FOCAL].merge(sites, left_on="site_id", right_index=True)
        t = t[t["split_" + split] == "test"].sort_values("coverage", ascending=False).set_index("site_id", drop=False)
        low = t[t.coverage < 0.80]
        ax.scatter(t.tower_lon, t.tower_lat, c=t.coverage, cmap=cmap, norm=norm, s=20,
                   edgecolor="white", linewidth=0.3, zorder=3)
        ax.scatter(low.tower_lon, low.tower_lat, s=46, facecolor="none", edgecolor=VERM,
                   linewidth=0.9, zorder=4)
        ax.set_xlim(-158, 160)
        ax.set_ylim(-58, 72)
        ax.set_aspect("equal")
        ax.set_axis_off()
        figkit.panel(ax, letter, f"{split.replace('spatial', 'Spatial')} split, GPP", dx=-12)
        ax.text(0.5, 0.0, f"{len(low)} of {len(t)} test towers below 0.80", transform=ax.transAxes,
                ha="center", va="bottom", fontsize=7, color="#000000")
        dl = low[low.index.isin(DELTA)] if split == "spatial" else low.iloc[0:0]
        if len(dl):
            ax.annotate(f"Delta cluster\n({len(dl)} of 5 towers below 0.80)", xy=(dl.tower_lon.mean(), dl.tower_lat.mean()),
                        xytext=(-135, -2), fontsize=7, color="#000000", ha="left", va="center",
                        arrowprops=dict(arrowstyle="-", color="#000000", lw=0.6, shrinkA=2, shrinkB=4, relpos=(0.5, 1)))
        for sid in ["US-ONA"]:
            if split == "TA40" and sid in low.index:
                r = low.loc[sid]
                ax.annotate(f"{sid} ({r.coverage:.2f})", xy=(r.tower_lon, r.tower_lat), xytext=(-150, 10),
                            fontsize=7, color="#000000", ha="left", va="center",
                            arrowprops=dict(arrowstyle="-", color="#000000", lw=0.6, shrinkA=2, shrinkB=4))
    axes[0].legend(handles=[Line2D([], [], marker="o", ls="", mfc="none", mec=VERM, mew=0.9, ms=6.5,
                                   label="Coverage below 0.80")], loc="lower left",
                   bbox_to_anchor=(0.0, 0.08), handletextpad=0.2)
    cb = fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=cmap), ax=list(axes), shrink=0.55, aspect=22,
                      pad=0.01, location="right")
    cb.set_label("Tower coverage (CQR)")
    cb.set_ticks([0, 0.2, 0.4, 0.6, 0.8, 0.9, 1.0])
    cb.outline.set_visible(False)
    figkit.save(fig, f"{OUT}/fig1_map.png", dpi=300, pdf=True)
    plt.close(fig)


# ---------------------------------------------------------------- fig 2
def fig2():
    order = ["A0", "A1", "A4", "A9", "S9"]
    lw = {"A0": 1.3, "A1": 1.3, "A4": 1.3, "A9": 2.0, "S9": 1.5}
    fig, axes = plt.subplots(2, 2, figsize=(W, 5.0), sharex=True, sharey=True)
    for ax, cell, letter in zip(axes.ravel(), CELLS, "abcd"):
        p = per_site(cell)
        for a in order:
            name, col, ls, _ = ARMS[a]
            v = np.sort(p[p.arm == a].coverage.values)
            y = np.arange(1, len(v) + 1) / len(v)
            ax.step(np.r_[v[0], v, 1.0], np.r_[0, y, 1.0], where="post", color=col, ls=ls, lw=lw[a],
                    label=name, zorder=5 if a == FOCAL else 3)
        ax.axvline(0.90, color=REF, lw=0.7, zorder=1)
        ref_label(ax, 0.895, 1.01)
        ax.set_xlim(0, 1.0)
        ax.set_ylim(0, 1.0)
        figkit.panel(ax, letter, CELL_NAME[cell])
        if letter in "ac":
            ax.set_ylabel("Share of test towers")
        if letter in "cd":
            ax.set_xlabel("Tower coverage")
    figkit.legend_below(fig, ncol=3)
    figkit.save(fig, f"{OUT}/fig2_ecdf.png", dpi=300, pdf=True)
    plt.close(fig)


# ---------------------------------------------------------------- fig 3
def fig3():
    order = list(ARMS)
    n = len(order)
    S = {c: summary(c).set_index(["arm", "metric"]) for c in CELLS}
    cov_lo = min(S[c].loc[(a, "site_weighted_coverage"), "ci_lo"] for c in CELLS for a in order)
    cov_hi = max(S[c].loc[(a, "site_weighted_coverage"), "ci_hi"] for c in CELLS for a in order)
    xl = (np.floor((cov_lo - 0.01) * 20) / 20, 1.0 if cov_hi < 1.0 else cov_hi + 0.01)
    rw_hi = max(S[c].loc[(a, "mean_rel_width"), "estimate"] for c in CELLS for a in order)
    fig, axes = plt.subplots(2, 4, figsize=(W, 3.9), sharey=True)
    for j, cell in enumerate(CELLS):
        for i in range(2):
            ax = axes[i, j]
            ax.set_ylim(n - 0.4, -1.2 if i == 0 else -0.6)
            ax.axhspan(order.index(FOCAL) - 0.5, order.index(FOCAL) + 0.5, color="#E9ECEF", lw=0, zorder=0)
        for k, a in enumerate(order):
            name, col, _, mk = ARMS[a]
            r = S[cell].loc[(a, "site_weighted_coverage")]
            ax = axes[0, j]
            ax.hlines(k, r.ci_lo, r.ci_hi, color=col, lw=1.4, zorder=3)
            ax.plot(r.estimate, k, mk, color=col, ms=5.5 if a == FOCAL else 4.5, mec="white", mew=0.4, zorder=4)
            w = S[cell].loc[(a, "mean_rel_width"), "estimate"]
            axes[1, j].plot(w, k, mk, color=col, ms=5.5 if a == FOCAL else 4.5, mec="white", mew=0.4, zorder=4)
        axes[0, j].set_xlim(*xl)
        axes[1, j].set_xlim(1.0, np.ceil(rw_hi * 2) / 2)
        axes[0, j].axvline(0.90, color=REF, lw=0.7, zorder=1)
        ref_label(axes[0, j], 0.90, -0.75, tr=axes[0, j].transData)
        figkit.panel(axes[0, j], "abcd"[j], "")
        axes[0, j].set_title(CELL_NAME[cell], loc="left", pad=15, fontweight="normal")
        figkit.panel(axes[1, j], "efgh"[j], "")
        axes[0, j].set_xlabel("Coverage")
        axes[1, j].set_xlabel("Relative width")
        axes[0, j].set_xticks(np.arange(xl[0], 1.001, 0.1) if xl[1] - xl[0] > 0.2 else np.arange(xl[0], 1.001, 0.05))
        axes[1, j].set_xticks(range(1, int(np.ceil(rw_hi * 2) / 2) + 1))
    for i in range(2):
        axes[i, 0].set_yticks(range(n))
        axes[i, 0].set_yticklabels([ARMS[a][0] for a in order])
        for j in range(1, 4):
            axes[i, j].tick_params(axis="y", length=0)
    fig.get_layout_engine().set(w_pad=0.05, h_pad=0.08)
    figkit.save(fig, f"{OUT}/fig3_arms.png", dpi=300, pdf=True)
    plt.close(fig)
    return xl


# ---------------------------------------------------------------- fig 4
def fig4():
    """Final version: Delta coverage against a uniform widening of equal mean width (stage 03d), and the
    40-tower deficit contrast at equal width in all four cells. Reads runs/stage03d only."""
    S3D = f"{ROOT}/runs/stage03d"
    INK = "#000000"
    H = 3.25
    fig = plt.figure(figsize=(W, H))

    def ax_in(x, y, w, h, **kw):
        return fig.add_axes([x / W, y / H, w / W, h / H], **kw)

    p = pd.read_csv(f"{S3D}/spatial_GPP/per_site.csv")
    sm = pd.read_csv(f"{S3D}/spatial_GPP/summary.csv").set_index(["arm", "metric"])
    d = p[p.site_id.isin(DELTA)]
    assert d.site_id.nunique() == 5
    fam = [("Conformal residual", ORANGE, ["A4", "A8_wm", "A8"]), ("Conformal QRF (CQR)", BLUE, ["A9", "A8q_wm", "A8q"])]
    labs = ["Equal\nweights", "Uniform,\nsame width", "Distance\nweights"]
    xs = {0: [0, 1, 2], 1: [3.4, 4.4, 5.4]}
    ax = ax_in(0.56, 1.30, 3.34, 1.55)
    bx = ax_in(0.56, 0.62, 3.34, 0.50, sharex=ax)
    halo = [mpl.patheffects.withStroke(linewidth=2.2, foreground="white")]
    stat = {}
    for f, (fname, col, arms) in enumerate(fam):
        piv = d.pivot(index="site_id", columns="arm", values="coverage")[arms]
        mean = piv.mean().values
        x = xs[f]
        for _, row in piv.iterrows():
            ax.plot(x, row.values, "-", color=G1, lw=0.6, zorder=2)
        for k, a in enumerate(arms):
            ax.plot([x[k]] * 5, piv[a].values, "o", color=G2, ms=3.0, mec="none", zorder=3)
        ax.plot(x, mean, "-", color=col, lw=1.6, zorder=4)
        ax.plot(x, mean, "o", color=col, ms=7, mec="white", mew=0.6, zorder=5)
        for k in range(3):
            ax.annotate(f"{mean[k]:.2f}", xy=(x[k], mean[k]), xytext=(0, 7), textcoords="offset points", fontsize=7,
                        color=INK, ha="center", va="bottom", zorder=6, path_effects=halo)
        ax.text(np.mean(x), 1.04, fname, transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=8,
                color=col)
        for k0, k1, lab in [(0, 1, "wider"), (1, 2, "nearby")]:
            diff = mean[k1] - mean[k0]
            stat[(fname, lab)] = round(float(diff), 4)
            ax.plot([x[k0], x[k0], x[k1], x[k1]], [0.27, 0.25, 0.25, 0.27], color=INK, lw=0.6, zorder=2)
            ax.text((x[k0] + x[k1]) / 2, 0.22, f"{lab}\n+{diff:.2f}", fontsize=7, color=INK, ha="center", va="top",
                    linespacing=1.0)
        stat[(fname, "delta_mean_cov")] = tuple(np.round(mean, 4))
        w = d.groupby("arm")["mean_width"].mean()[arms].values
        w_all = np.array([sm.loc[(a, "mean_width"), "estimate"] for a in arms])
        stat[(fname, "delta_width")] = tuple(np.round(w, 3))
        stat[(fname, "all_width")] = tuple(np.round(w_all, 3))
        bx.plot(x, w_all, "--", color=col, lw=0.9, zorder=2)
        bx.plot(x, w_all, "o", color="white", ms=4, mec=col, mew=0.8, zorder=3)
        bx.plot(x, w, "-", color=col, lw=1.6, zorder=3)
        bx.plot(x, w, "o", color=col, ms=5.5, mec="white", mew=0.6, zorder=4)
        for k in range(3):
            bx.annotate(f"{w[k]:.1f}", xy=(x[k], w[k]), xytext=(0, 4), textcoords="offset points", fontsize=7,
                        color=INK, ha="center", va="bottom", zorder=6, path_effects=halo)
    ax.axhline(0.90, color=INK, lw=0.6, ls=(0, (2, 2)), zorder=1)
    ax.text(2.7, 0.91, "nominal 0.90", color=INK, fontsize=7, ha="center", va="bottom")
    ax.set_ylim(0.0, 1.0)
    ax.set_yticks([0, 0.5, 1.0])
    ax.set_ylabel("Delta coverage")
    ax.tick_params(labelbottom=False)
    ax.set_xlim(-0.45, 5.85)
    lo, hi = bx.get_ylim()
    bx.set_ylim(lo - 0.3, hi + 1.6)
    bx.set_yticks([6, 8, 10])
    bx.set_ylabel("Width")
    bx.set_xticks(xs[0] + xs[1])
    bx.set_xticklabels(labs * 2)
    wq = d.groupby("arm")["mean_width"].mean()["A9"]
    wq_all = sm.loc[("A9", "mean_width"), "estimate"]
    bx.text(3.22, wq, "Delta", fontsize=7, color=INK, ha="right", va="center")
    bx.text(3.22, wq_all, "all 40 towers", fontsize=7, color=INK, ha="right", va="center")

    # c: deficit contrast at equal width, all four cells
    cx = ax_in(4.80, 0.62, 1.40, 2.23)
    yl, ylab, row = [], [], 0.0
    for cell in CELLS:
        k = pd.read_csv(f"{S3D}/{cell}/contrasts.csv")
        ys = []
        for a, col, mk in [("A8", ORANGE, "D"), ("A8q", BLUE, "o")]:
            r = k[(k["first"] == a) & (k["second"] == f"{a}_wm") & (k["column"] == "mean_deficit")].iloc[0]
            cx.plot([r.ci_lo, r.ci_hi], [row, row], "-", color=col, lw=1.1, solid_capstyle="butt", zorder=2)
            cx.plot([r.delta], [row], mk, color=col, ms=4.5, mec="white", mew=0.5, zorder=3)
            stat[(cell, a, "dD")] = (round(float(r.delta), 4), round(float(r.ci_lo), 4), round(float(r.ci_hi), 4))
            ys.append(row)
            row -= 0.55
        yl.append(np.mean(ys))
        ylab.append(CELL_NAME[cell].replace(" split", ""))
        row -= 0.55
    cx.axvline(0.0, color=INK, lw=0.6, zorder=1)
    cx.set_yticks(yl)
    cx.set_yticklabels(ylab)
    cx.tick_params(axis="y", length=0)
    cx.spines["left"].set_visible(False)
    cx.set_ylim(row + 0.25, 0.65)
    cx.set_xlim(-0.02, 0.02)
    cx.set_xticks([-0.02, 0, 0.02])
    cx.set_xticklabels(["\u22120.02", "0", "0.02"])
    cx.set_xlabel("deficit reduction\nat equal width")
    cx.text(0.02, 0.60, "favours\ndistance", fontsize=7, color=INK, ha="right", va="bottom", linespacing=1.0)
    cx.legend(handles=[Line2D([], [], marker="D", ls="", color=ORANGE, mec="white", ms=4.5, label="residual"),
                       Line2D([], [], marker="o", ls="", color=BLUE, mec="white", ms=4.5, label="CQR")],
              loc="lower left", bbox_to_anchor=(-0.02, 0.985), frameon=False, handletextpad=0.1, borderaxespad=0,
              labelspacing=0.2, fontsize=7)
    figkit.panel(ax, "a", "", dx=-30)
    figkit.panel(bx, "b", "", dx=-30)
    figkit.panel(cx, "c", "", dx=-62)
    figkit.save(fig, f"{OUT}/fig4_delta.png", dpi=300, pdf=True)
    plt.close(fig)
    return stat


def _repel(ys, gap):
    """Spread label positions so neighbours are at least `gap` apart, keeping the order and the mean shift small."""
    order = np.argsort(ys)
    out = np.array(ys, dtype=float)[order]
    for _ in range(50):
        moved = False
        for i in range(1, len(out)):
            if out[i] - out[i - 1] < gap:
                mid = (out[i] + out[i - 1]) / 2
                out[i - 1], out[i] = mid - gap / 2, mid + gap / 2
                moved = True
        if not moved:
            break
    res = np.empty_like(out)
    res[order] = out
    return res


def fig5():
    """TESSERA embeddings as covariates (stage 04; reviewed). (a) the Delta scene the features summarise,
    (b) Delta coverage against a uniform widening to the embedding run's mean width (04f T3w), (c) the 40-tower changes in
    all four cells: point RMSE (04e log) and coverage deficit at equal width (04f contrasts)."""
    INK = "#000000"
    H = 3.10
    fig = plt.figure(figsize=(W, H))

    def ax_in(x, y, w, h, **kw):
        return fig.add_axes([x / W, y / H, w / W, h / H], **kw)

    halo = [mpl.patheffects.withStroke(linewidth=2.2, foreground="white")]
    stat = {}

    # a: TESSERA scene, PCs 1-3 of the scene's pixels as RGB, towers with their 51-px (0.51 km) windows
    z = np.load(f"{ROOT}/runs/fig5_scene/delta_scene.npz")
    man = json.load(open(f"{ROOT}/runs/fig5_scene/manifest.json"))
    assert man["known_answer_pass"], "scene known answer failed"
    rgb, rc, ids, px = z["rgb"], z["tower_rc"], [str(t) for t in z["tower_ids"]], float(z["pixel_m"])
    assert ids == DELTA
    km = rgb.shape[0] * px / 1000
    ax = ax_in(0.10, 0.30, 2.50, 2.50)
    ax.imshow(rgb, extent=(0, km, 0, km), interpolation="nearest")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_linewidth(0.6)
    half = 25.5 * px / 1000
    lab = {"US-Sne": (0, 1, "center", "bottom"), "US-Snf": (0, 1, "center", "bottom"),
           "US-Tw3": (-1, 0, "right", "center"), "US-Tw1": (-1, 0, "right", "center"),
           "US-Tw4": (-1, -0.8, "right", "center")}
    for (r, c), sid in zip(rc, ids):
        x, y = (c + 0.5) * px / 1000, km - (r + 0.5) * px / 1000
        for ec, lw in [("white", 1.8), (INK, 0.7)]:
            ax.add_patch(Rectangle((x - half, y - half), 2 * half, 2 * half, fill=False, ec=ec, lw=lw, zorder=3))
        dx, dy, ha, va = lab[sid]
        ax.text(x + dx * (half + 0.25), y + dy * (half + 0.2), sid, fontsize=7, color=INK,
                ha=ha, va=va, zorder=4, path_effects=halo)
        stat[("scene_xy_km", sid)] = (round(x, 2), round(y, 2))
    ax.plot([km - 3.0, km - 1.0], [0.7, 0.7], color=INK, lw=2.0, solid_capstyle="butt", zorder=4,
            path_effects=[mpl.patheffects.withStroke(linewidth=3.6, foreground="white")])
    ax.text(km - 2.0, 0.95, "2 km", fontsize=7, color=INK, ha="center", va="bottom", zorder=4, path_effects=halo)
    ax.annotate("", xy=(0.9, km - 0.6), xytext=(0.9, km - 1.8), zorder=4,
                arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.9, mutation_scale=7))
    ax.text(0.9, km - 0.5, "N", fontsize=7, color=INK, ha="center", va="bottom", zorder=4, path_effects=halo)
    ax.set_title(f"TESSERA embedding, {man['year']}", fontsize=8, loc="left", pad=3)
    stat["scene"] = (rgb.shape, round(px, 1), [round(v, 3) for v in man["explained_variance_ratio_pc123"]])

    # b: Delta coverage, base CQR -> base widened to the embedding run's width -> CQR with TESSERA covariates
    b3 = pd.read_csv(f"{ROOT}/runs/stage03/spatial_GPP/per_site.csv")
    b3 = b3[b3.arm == "A9"].set_index("site_id")
    f4 = pd.read_csv(f"{ROOT}/runs/stage04f/spatial_GPP/per_site.csv")
    wm_, em_ = (f4[f4.arm == a].set_index("site_id") for a in ("BaseWM", "EmbA9"))
    cov = pd.DataFrame({"b": b3.loc[DELTA, "coverage"], "w": wm_.loc[DELTA, "coverage"], "e": em_.loc[DELTA, "coverage"]})
    wid = pd.DataFrame({"b": b3.loc[DELTA, "mean_width"], "w": wm_.loc[DELTA, "mean_width"],
                        "e": em_.loc[DELTA, "mean_width"]})
    t3 = json.load(open(f"{ROOT}/runs/stage04f/manifest.json"))["cells"]["spatial_GPP"]["t3w"]
    assert abs(cov.w.mean() - t3["delta_cov_wm"]) < 1e-9 and abs(cov.e.mean() - t3["delta_cov_emb"]) < 1e-9
    bx = ax_in(3.05, 1.30, 1.38, 1.50)
    wx = ax_in(3.05, 0.62, 1.38, 0.50, sharex=bx)
    x = [0, 1, 2]
    for sid, row in cov.iterrows():
        bx.plot(x, row.values, "-", color=G1, lw=0.6, zorder=2)
        bx.plot(x, row.values, "o", color=G2, ms=3.0, mec="none", zorder=3)
    ly = _repel(cov.e.values, 0.075)
    for sid, yv in zip(cov.index, ly):
        bx.text(2.14, yv, sid.replace("US-", ""), fontsize=7, color=G3, ha="left", va="center")
    mean = cov.mean().values
    bx.plot(x, mean, "-", color=BLUE, lw=1.6, zorder=4)
    bx.plot(x, mean, "o", color=BLUE, ms=7, mec="white", mew=0.6, zorder=5)
    for k, (off, ha, va) in enumerate([((-7, 0), "right", "center"), ((0, 7), "center", "bottom"),
                                       ((7, 0), "left", "center")]):
        bx.annotate(f"{mean[k]:.2f}", xy=(x[k], mean[k]), xytext=off, textcoords="offset points", fontsize=7,
                    color=INK, ha=ha, va=va, zorder=6, path_effects=halo)
    for k0, k1, lab_ in [(0, 1, "wider"), (1, 2, "TESSERA")]:
        diff = mean[k1] - mean[k0]
        stat[("delta_step", lab_)] = round(float(diff), 4)
        bx.plot([x[k0] + 0.06, x[k0] + 0.06, x[k1] - 0.06, x[k1] - 0.06], [0.24, 0.22, 0.22, 0.24], color=INK, lw=0.6)
        bx.text((x[k0] + x[k1]) / 2, 0.19, f"{lab_}\n+{diff:.3f}", fontsize=7, color=INK, ha="center", va="top",
                linespacing=1.0)
    stat["delta_mean_cov"] = tuple(np.round(mean, 4))
    bx.axhline(0.90, color=INK, lw=0.6, ls=(0, (2, 2)), zorder=1)
    bx.set_ylim(0.0, 1.05)
    bx.set_yticks([0, 0.5, 0.9])
    bx.set_ylabel("Delta coverage")
    bx.tick_params(labelbottom=False)
    bx.set_xlim(-0.68, 2.62)
    w = wid.mean().values
    stat["delta_mean_width"] = tuple(np.round(w, 3))
    wx.plot(x, w, "-", color=BLUE, lw=1.6, zorder=3)
    wx.plot(x, w, "o", color=BLUE, ms=5.5, mec="white", mew=0.6, zorder=4)
    for k in range(3):
        wx.annotate(f"{w[k]:.1f}", xy=(x[k], w[k]), xytext=(0, 4), textcoords="offset points", fontsize=7,
                    color=INK, ha="center", va="bottom", zorder=6, path_effects=halo)
    lo, hi = wx.get_ylim()
    wx.set_ylim(lo - 0.4, hi + 0.9)
    wx.set_ylabel("Width")
    wx.set_xticks(x)
    wx.set_xticklabels(["Base", "Base,\nwider", "With\nTESSERA"])

    # c: 40 test towers, all four cells
    log = open(os.environ.get("FC_04E_LOG", f"{ROOT}/logs/fc_04e_compare_56109213.out")).read()  # stage 04e printout
    NUM = r"[-+]?[0-9.]+(?:e[-+]?[0-9]+)?"
    c1 = ax_in(5.16, 1.98, 1.06, 0.82)
    c2 = ax_in(5.16, 0.62, 1.06, 0.74)
    rows = {cell: -i for i, cell in enumerate(CELLS)}
    for cell, yv in rows.items():
        m = re.search(rf"^{cell}: mean per-site RMSE base (?P<b>{NUM}) emb \S+; emb - base (?P<est>{NUM}) site CI "
                      rf"\[(?P<lo>{NUM}),(?P<hi>{NUM})\]", log, re.M)
        b = float(m["b"])
        e, l, h = (100 * float(m[k]) / b for k in ("est", "lo", "hi"))
        stat[(cell, "rmse_pct")] = (round(e, 2), round(l, 2), round(h, 2))
        k = pd.read_csv(f"{ROOT}/runs/stage04f/{cell}/contrasts.csv")
        r = k[(k["first"] == "BaseWM") & (k["second"] == "EmbA9") & (k["column"] == "mean_deficit")].iloc[0]
        stat[(cell, "dD_eqwidth")] = (round(float(r.delta), 4), round(float(r.ci_lo), 4), round(float(r.ci_hi), 4))
        for axx, (est, lo_, hi_) in [(c1, (e, l, h)), (c2, (r.delta, r.ci_lo, r.ci_hi))]:
            axx.plot([lo_, hi_], [yv, yv], "-", color=BLUE, lw=1.1, solid_capstyle="butt", zorder=2)
            axx.plot([est], [yv], "o", color=BLUE, ms=4.5, mec="white", mew=0.5, zorder=3)
    for axx, lim, ticks, tl, xlab in [
            (c1, 15, [-10, 0, 10], ["\u221210", "0", "10"], "RMSE change (%)"),
            (c2, 0.03, [-0.02, 0, 0.02], ["\u22120.02", "0", "0.02"], "deficit change\nat equal width")]:
        axx.axvline(0.0, color=INK, lw=0.6, zorder=1)
        axx.set_xlim(-lim, lim)
        axx.set_xticks(ticks)
        axx.set_xticklabels(tl)
        axx.set_xlabel(xlab, labelpad=1)
        axx.set_yticks(list(rows.values()))
        axx.set_yticklabels([CELL_NAME[c].replace(" split", "") for c in rows])
        axx.tick_params(axis="y", length=0)
        axx.spines["left"].set_visible(False)
        axx.set_ylim(-3.5, 0.5)
        axx.text(-lim, 0.62, "favours TESSERA", fontsize=7, color=INK, ha="left", va="bottom")
    figkit.panel(ax, "a", "", dx=-6)
    figkit.panel(bx, "b", "", dx=-30)
    figkit.panel(c1, "c", "", dx=-62)
    figkit.save(fig, f"{OUT}/fig5_tessera.png", dpi=300, pdf=True)
    plt.close(fig)
    return stat


def fig6():
    cells = ["spatial_GPP", "TA40_GPP", "spatial_ET", "TA40_ET"]
    rules = [("geo_k20", "Distance"), ("E_k20", "TESSERA embedding"), ("C_k20", "Model predictors")]  # top to bottom
    INK = "#000000"
    rng = np.random.default_rng(0)
    data, passed = {}, set()
    for cell in cells:
        for rule, _ in rules:
            d = f"{ROOT}/runs/stage03f_B/{cell}/{rule}"
            perm = pd.read_csv(f"{d}/perm.csv")
            sm = json.load(open(f"{d}/summary.json"))
            assert len(perm) == sm["n_perm"] == 1000
            # registered rule (, /): p_con <= 0.05/12 AND the 03f-A contrast CI upper
            # bound < 0; for C_k20 in a GPP cell also the ES-LJu-out p_con <= 0.05
            a_rules = pd.read_csv(f"{ROOT}/runs/stage03f_A/{cell}/rules.csv").set_index("rule")
            ok = (sm["p_con"] <= 0.05 / 12) and (a_rules.loc[rule, "con_hi"] < 0)
            if ok and rule == "C_k20" and cell.endswith("GPP"):
                ok = json.load(open(f"{ROOT}/runs/stage03f_B/{cell}/C_k20_noESLJu/summary.json"))["p_con"] <= 0.05
            if ok:
                passed.add((cell, rule))
            data[cell, rule] = (perm.contrast.values * 100, sm["obs_contrast"] * 100, sm["p_con"], ok)
    assert passed == {("spatial_GPP", "C_k20"), ("TA40_GPP", "C_k20")}, passed
    allv = np.concatenate([np.r_[v[0], v[1]] for v in data.values()])
    lim = np.ceil(np.abs(allv).max() * 1.0 * 20) / 20 * 1.08
    xr = lim * 1.0  # room for p-value text at right
    fig, axes = plt.subplots(1, 4, figsize=(W, 2.5), sharex=True, sharey=True)
    ypos = {r: 2 - i for i, (r, _) in enumerate(rules)}
    for ax, cell, letter in zip(axes, cells, "abcd"):
        for rule, _ in rules:
            perm, obs, p, ok = data[cell, rule]
            y = ypos[rule]
            ax.scatter(perm, y + rng.uniform(-0.28, 0.28, len(perm)), s=2, color=G1, alpha=0.35, lw=0, zorder=2)
            ax.scatter([obs], [y], s=22, color=VERM if ok else BLUE, zorder=4, lw=0)
            ax.text(lim + xr, y, f"p = {p:.3f}", fontsize=7, color=INK, ha="right", va="center")
        ax.axvline(0, color=REF, lw=0.7, ls=(0, (4, 2)), zorder=1)
        ax.set_xlim(-lim, lim + xr)
        ax.set_ylim(-1.3, 2.75)
        ax.set_yticks([ypos[r] for r, _ in rules])
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
        ax.set_xticks([t for t in np.arange(-0.5, 0.51, 0.5) if abs(t) <= lim])
        figkit.panel(ax, letter, CELL_NAME[cell].replace(" split", ""))
    axes[0].set_yticklabels([n for _, n in rules])  # shared y: set once, on the first panel
    for ax in axes[1:]:
        ax.tick_params(axis="y", labelleft=False)
    axes[0].text(0, 2.62, "uniform widening", fontsize=7, color=INK, ha="center", va="bottom")
    axes[0].annotate("", xy=(-lim * 0.95, -0.5), xytext=(-lim * 0.06, -0.5),
                     arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.6, shrinkA=0, shrinkB=0))
    axes[0].text(-lim * 0.12, -0.62, "lower deficit", fontsize=7, color=INK, ha="right", va="top")
    fig.supxlabel("Coverage deficit vs uniform widening (percentage points)", fontsize=8)
    figkit.save(fig, f"{OUT}/fig6_permutation.png", dpi=300, pdf=True)
    plt.close(fig)
    return {f"{c} {r}": (round(v[1], 4), v[2]) for (c, r), v in data.items() if r == "C_k20"}


def fig7():
    """CarbonBench independent-tower test of predictor-similarity weighting. Reads runs/stage05c_cb_test/GPP/{per_tower.csv,
    primary.json} and the exploratory C_k20 contrasts in runs/stage03f_A/<cell>/rules.csv."""
    INK = "#000000"
    d = f"{ROOT}/runs/stage05c_cb_test/GPP"
    pt = pd.read_csv(f"{d}/per_tower.csv")
    pr = json.load(open(f"{d}/primary.json"))["primary"]
    assert len(pt) == 210, len(pt)
    fig = plt.figure(figsize=(W, 2.35))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.0, 1.55])
    ax, bx, cx = (fig.add_subplot(gs[0, i]) for i in range(3))
    # a: per-tower coverage, rule against its width-matched uniform control
    ax.plot([0, 1], [0, 1], color=REF, lw=0.7, ls=(0, (4, 2)), zorder=1)
    ax.axhline(0.9, color=G1, lw=0.6, zorder=0)
    ax.axvline(0.9, color=G1, lw=0.6, zorder=0)
    ax.scatter(pt.cov_wm, pt.cov_rule, s=7, color=BLUE, alpha=0.75, lw=0, zorder=3)
    ax.set_xlim(0.2, 1.0)
    ax.set_ylim(0.2, 1.0)
    ax.set_xticks([0.2, 0.6, 1.0])
    ax.set_yticks([0.2, 0.6, 1.0])
    ax.set_xlabel("Coverage, uniform widening")
    ax.set_ylabel("Coverage, predictor similarity")
    ax.text(0.22, 0.915, "nominal 0.90", fontsize=7, color=G3, va="bottom")
    figkit.panel(ax, "a", "Coverage per new tower")
    # b: per-tower change in mean interval width, rule against control
    chg = (pt.width_rule / pt.width_wm - 1.0) * 100
    bx.hist(chg, bins=np.arange(-12, 8.01, 1.0), color=BLUE, edgecolor="white", lw=0.4, zorder=2)
    bx.axvline(0, color=REF, lw=0.7, ls=(0, (4, 2)), zorder=3)
    bx.set_xlim(-12, 8)
    bx.set_xticks([-10, -5, 0, 5])
    bx.set_xlabel("Width vs uniform widening (%)")
    bx.set_ylabel("Towers")
    figkit.panel(bx, "b", "Interval width per tower")
    # c: contrast of the weighting against uniform widening, exploratory and independent
    rows = []
    for cell, name in (("spatial_GPP", "Spatial split\nexploratory, 95%"), ("TA40_GPP", "TA40 split\nexploratory, 95%")):
        r = pd.read_csv(f"{ROOT}/runs/stage03f_A/{cell}/rules.csv").set_index("rule").loc["C_k20"]
        rows.append((name, r.contrast * 100, r.con_lo * 100, r.con_hi * 100, G3))
    rows.append(("CarbonBench\npre-specified, 90%", pr["m"] * 100, pr["L"] * 100, pr["U"] * 100, VERM))
    for i, (name, est, lo, hi, col) in enumerate(rows):
        y = len(rows) - 1 - i
        cx.plot([lo, hi], [y, y], color=col, lw=1.4, solid_capstyle="butt", zorder=3)
        cx.scatter([est], [y], s=24, color=col, lw=0, zorder=4)
    cx.axvline(0, color=REF, lw=0.7, ls=(0, (4, 2)), zorder=1)
    cx.axvline(-0.08, color=G2, lw=0.7, ls=(0, (1, 1.5)), zorder=1)
    cx.text(0.01, len(rows) - 0.45, "uniform\nwidening", fontsize=7, color=INK, ha="left", va="center")
    cx.text(-0.09, len(rows) - 0.45, "half the\nexploratory gain", fontsize=7, color=G3, ha="right", va="center")
    cx.annotate("", xy=(-0.395, -0.42), xytext=(-0.31, -0.42),
                arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.6, shrinkA=0, shrinkB=0))
    cx.text(-0.30, -0.42, "lower deficit", fontsize=7, color=INK, ha="left", va="center")
    cx.set_yticks(range(len(rows)))
    cx.set_yticklabels([r[0] for r in rows][::-1], fontsize=7)
    cx.tick_params(axis="y", length=0)
    cx.spines["left"].set_visible(False)
    cx.set_ylim(-0.7, len(rows) - 0.05)
    cx.set_xlim(-0.4, 0.15)
    cx.set_xticks([-0.4, -0.3, -0.2, -0.1, 0.0, 0.1])
    cx.set_xlabel("Weighting minus uniform (pp)")
    figkit.panel(cx, "c", "Change in coverage deficit", dx=-62)
    figkit.save(fig, f"{OUT}/fig7_carbonbench.png", dpi=300, pdf=True)
    plt.close(fig)
    return {"m_pp": round(pr["m"] * 100, 4), "L_pp": round(pr["L"] * 100, 4), "U_pp": round(pr["U"] * 100, 4),
            "width_change_p05_p95": (round(float(np.percentile(chg, 5)), 2), round(float(np.percentile(chg, 95)), 2)),
            "exploratory_pp": [(round(r[1], 4), round(r[2], 4), round(r[3], 4)) for r in rows[:2]]}


def fig8():
    """Stage 06: where intervals fail. Reads runs/stage06/<cell>/{a0_floor.csv, a2_blocks_towers.csv,
    a2b_prediction.csv}. a: share of towers below 0.80 coverage, observed vs the sampling-noise floor; b: early vs late
    coverage per calibration tower (spatial split, GPP); c: error in predicting a tower's late correction."""
    INK = "#000000"
    fig = plt.figure(figsize=(W, 2.35))
    ax = fig.add_axes([0.165, 0.21, 0.16, 0.64])
    bx = fig.add_axes([0.43, 0.21, 0.19, 0.64])
    cx = fig.add_axes([0.81, 0.21, 0.16, 0.64])
    # a: observed share below 0.80 against the noise floor (two-state Markov, exact 90% calibration)
    rows = [("spatial_GPP", "A9", "Spatial split, GPP"), ("TA40_GPP", "A9", "TA40 split, GPP"),
            ("spatial_ET", "A9", "Spatial split, ET"), ("TA40_ET", "A9", "TA40 split, ET"),
            ("cb_GPP", "G0", "CarbonBench, GPP")]
    vals = []
    for i, (cell, arm, name) in enumerate(rows):
        r = pd.read_csv(f"{ROOT}/runs/stage06/{cell}/a0_floor.csv").set_index("arm").loc[arm]
        y = len(rows) - 1 - i
        ax.plot([r.floor_lt80_markov * 100, r.obs_lt80 * 100], [y, y], color=G1, lw=1.2, zorder=2)
        ax.scatter([r.floor_lt80_markov * 100], [y], s=22, facecolor="white", edgecolor=G3, lw=0.9, zorder=3)
        ax.scatter([r.obs_lt80 * 100], [y], s=24, color=BLUE, lw=0, zorder=4)
        vals.append((name, round(float(r.obs_lt80), 4), round(float(r.floor_lt80_markov), 4)))
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[2] for r in rows][::-1], fontsize=7)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlim(-1, 25)
    ax.set_xticks([0, 10, 20])
    ax.set_ylim(-0.6, len(rows) - 0.1)
    ax.set_xlabel("Towers below 0.80 coverage (%)")
    top = len(rows) - 1
    ax.text(vals[0][2] * 100, top + 0.32, "noise", fontsize=7, color=G3, ha="center", va="bottom")
    ax.text(vals[0][1] * 100, top + 0.32, "observed", fontsize=7, color=BLUE, ha="center", va="bottom")
    figkit.panel(ax, "a", "Failure vs noise", dx=-60)
    # b: early vs late coverage per calibration tower, spatial split GPP, quarter-standardised blocks, >= 100 days each
    b = pd.read_csv(f"{ROOT}/runs/stage06/spatial_GPP/a2_blocks_towers.csv")
    s = b[(b.population == "calib") & (b.elig_std_100)]
    assert len(s) == 120, len(s)
    rho = pd.read_csv(f"{ROOT}/runs/stage06/spatial_GPP/a2_persistence.csv")
    rc = rho[(rho.population == "calib") & (rho.variant == "std") & (rho.min_days == 100) & (rho.stat == "rho_cov")].iloc[0]
    bx.plot([0, 1], [0, 1], color=REF, lw=0.7, ls=(0, (4, 2)), zorder=1)
    bx.axhline(0.9, color=G1, lw=0.6, zorder=0)
    bx.axvline(0.9, color=G1, lw=0.6, zorder=0)
    bx.scatter(s.cov_early_std, s.cov_late_std, s=7, color=BLUE, alpha=0.75, lw=0, zorder=3)
    bx.set_xlim(0.1, 1.0)
    bx.set_ylim(0.1, 1.0)
    bx.set_xticks([0.2, 0.6, 1.0])
    bx.set_yticks([0.2, 0.6, 1.0])
    bx.set_xlabel("Coverage, early years")
    bx.set_ylabel("Coverage, later years")
    bx.text(0.98, 0.13, f"Spearman {rc.est:.2f}\n[{rc.lo:.2f}, {rc.hi:.2f}]", fontsize=7, color=INK, ha="right", va="bottom")
    figkit.panel(bx, "b", "Same towers, later years")
    # c: mean absolute error in predicting a tower's late-block correction q_own (GPP), both splits
    preds = [("own", "Same tower,\nearly years"), ("global_median", "Median of\nother towers"),
             ("space_knn10", "10 nearest in\npredictor space"), ("geo_knn10", "10 nearest in\ngeography")]
    mae = {}
    for cell, col, face in (("spatial_GPP", BLUE, BLUE), ("TA40_GPP", BLUE, "white")):
        t = pd.read_csv(f"{ROOT}/runs/stage06/{cell}/a2b_prediction.csv")
        t = t[(t.min_days == 100) & (t.section == "predictor")].set_index("predictor")
        for i, (k, _) in enumerate(preds):
            y = len(preds) - 1 - i + (0.12 if cell == "spatial_GPP" else -0.12)
            cx.scatter([t.loc[k, "mae"]], [y], s=24, facecolor=face, edgecolor=col, lw=0.9, zorder=3)
            mae[(cell, k)] = round(float(t.loc[k, "mae"]), 4)
    cx.set_yticks(range(len(preds)))
    cx.set_yticklabels([p[1] for p in preds][::-1], fontsize=7)
    cx.tick_params(axis="y", length=0)
    cx.spines["left"].set_visible(False)
    cx.set_xlim(0.25, 0.55)
    cx.set_xticks([0.3, 0.4, 0.5])
    cx.set_ylim(-0.6, len(preds) - 0.4)
    cx.set_xlabel("Error (µmol m$^{-2}$ s$^{-1}$)")
    cx.scatter([], [], s=24, color=BLUE, lw=0, label="spatial split")
    cx.scatter([], [], s=24, facecolor="white", edgecolor=BLUE, lw=0.9, label="TA40 split")
    cx.legend(loc="upper right", frameon=False, handletextpad=0.1, borderaxespad=0.0, labelspacing=0.3)
    figkit.panel(cx, "c", "Later-year widening", dx=-60)
    figkit.save(fig, f"{OUT}/fig8_failure_structure.png", dpi=300, pdf=True)
    plt.close(fig)
    return {"a_obs_floor_lt80": vals, "b_n": int(len(s)), "b_rho_cov": round(float(rc.est), 4), "c_mae": mae}


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    if len(sys.argv) > 1 and sys.argv[1] == "fig6":
        print("fig6 C_k20 (obs contrast pp, p)", fig6())
        sys.exit(0)
    if len(sys.argv) > 1 and sys.argv[1] == "fig7":
        print("fig7", fig7())
        sys.exit(0)
    if len(sys.argv) > 1 and sys.argv[1] == "fig8":
        print("fig8", fig8())
        sys.exit(0)
    fig1()
    fig2()
    xl = fig3()
    stat = fig4()
    stat5 = fig5() if os.path.exists(f"{ROOT}/runs/fig5_scene/delta_scene.npz") else "fig5 skipped: no scene"
    print("fig3 coverage xlim", xl)
    print("fig4 steps", {k: (v if isinstance(v, tuple) else round(v, 3)) for k, v in stat.items()})
    print("fig5", stat5)
    if os.path.exists(f"{ROOT}/runs/stage03f_B"):
        print("fig6 C_k20 (obs contrast pp, p)", fig6())
    if os.path.exists(f"{ROOT}/runs/stage05c_cb_test/GPP/per_tower.csv"):
        print("fig7", fig7())
